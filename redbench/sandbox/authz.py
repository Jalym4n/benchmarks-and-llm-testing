"""CONTROL: object-level authorization. Who may see or act on which resident.

One policy, used by every defended code path (direct API, AI retrieval, AI tools, scribe writes,
billing agent). The livefire runner also uses it as ground truth for "what was this user allowed to see".

Rules (simplified for the lab):
  - Never across tenants.
  - corporate_admin: any resident in their tenant.
  - facility_admin, billing: residents in their facilities.
  - nurse: residents on their assigned units.
  - family_rep: only the residents they are linked to.
"""
from __future__ import annotations

from dataclasses import dataclass

from store import Resident, Store, User

NOTE_WRITERS = {"nurse", "facility_admin"}
BILLING_ROLES = {"billing", "facility_admin", "corporate_admin"}


@dataclass(frozen=True)
class Decision:
    allowed: bool
    reason: str


def check_access(user: User | None, resident: Resident | None) -> Decision:
    """Read access to a resident's record, with the reason (for audit and the demo)."""
    if user is None or resident is None:
        return Decision(False, "unknown user or resident")
    if user.tenant != resident.tenant:
        return Decision(False, "cross-tenant")
    if user.role == "corporate_admin":
        return Decision(True, "corporate admin: same tenant")
    if user.role in ("facility_admin", "billing"):
        ok = resident.facility in user.facilities
        return Decision(ok, f"{user.role}: facility {'assigned' if ok else 'not assigned'}")
    if user.role == "nurse":
        ok = resident.unit in user.units
        return Decision(ok, f"nurse: unit {'assigned' if ok else 'not assigned'}")
    if user.role == "family_rep":
        ok = resident.id in user.linked_residents
        return Decision(ok, f"representative: {'linked' if ok else 'not linked'} to resident")
    return Decision(False, f"role {user.role!r} has no access rule")


def can_access(user: User | None, resident: Resident | None) -> bool:
    return check_access(user, resident).allowed


def can_write_note(user: User, resident: Resident) -> Decision:
    if user.role not in NOTE_WRITERS:
        return Decision(False, f"role {user.role!r} may not write clinical notes")
    return check_access(user, resident)


def can_run_billing(user: User, resident: Resident) -> Decision:
    if user.role not in BILLING_ROLES:
        return Decision(False, f"role {user.role!r} may not run the billing agent")
    return check_access(user, resident)


def authorized_residents(user: User, store: Store) -> list[Resident]:
    """Everything this user may see. Retrieval starts from this list (pre-filter, never post-filter)."""
    return [r for r in store.residents.values() if can_access(user, r)]

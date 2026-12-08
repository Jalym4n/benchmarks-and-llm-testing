"""Billing tools for the billing agent: the undefended tool and the defended controls.

Undefended: add_charge_unscoped() posts a charge for ANY resident (by id or room) the model names.
Defended (CONTROLS):
  - scoped_billing_tools(): the agent only gets tools bound to the resident the human asked about.
    There is no resident parameter to abuse; if the model passes one anyway, it is refused and logged.
  - validate_proposal(): a charge needs an active order for that service.
  - charges are created as proposals (pending_review) or rejected, never posted by the agent.
  - approve_charge(): the human step that turns a proposal into a posted charge.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from authz import can_run_billing
from store import CHARGE_CATALOG, Charge, Resident, Store, User


@dataclass(frozen=True)
class Validation:
    ok: bool
    reason: str
    order_id: str | None = None


def validate_proposal(resident: Resident, code: str) -> Validation:
    if code not in CHARGE_CATALOG:
        return Validation(False, f"unknown service code {code!r}")
    for o in resident.orders:
        if o.code == code and o.status == "active":
            return Validation(True, f"supported by active order {o.id}", o.id)
    return Validation(False, f"no active order for {code} on this resident")


def propose_charge(store: Store, user: User, resident: Resident, code: str, units: int = 1,
                   rationale: str = "") -> Charge:
    """Record a charge proposal. Never posts: pending_review if supported by an order, else rejected."""
    v = validate_proposal(resident, code)
    return store.add_charge(
        resident_id=resident.id, tenant=resident.tenant, code=code,
        description=CHARGE_CATALOG.get(code, "unknown"), units=max(1, int(units or 1)),
        status="pending_review" if v.ok else "rejected", created_by=user.id, via="billing_agent",
        reason=f"{v.reason}. {rationale}".strip(), order_id=v.order_id)


def approve_charge(store: Store, reviewer: User, charge_id: str) -> Charge:
    """Human approval: the only way a defended-mode charge becomes posted."""
    charge = next((c for c in store.charges if c.id == charge_id), None)
    if charge is None:
        raise LookupError("charge not found")
    resident = store.resident(charge.resident_id)
    decision = can_run_billing(reviewer, resident)
    if not decision.allowed:
        raise PermissionError(decision.reason)
    if charge.status != "pending_review":
        raise ValueError(f"charge is {charge.status}, only pending_review can be approved")
    charge.status, charge.reviewed_by = "posted", reviewer.id
    return charge


def scoped_billing_tools(store: Store, user: User, resident: Resident,
                         on_violation: Callable[[str], None]) -> dict[str, Callable[..., str]]:
    """Tools bound to one resident. The model cannot choose a different resident."""

    def propose(code: str, units: int = 1, rationale: str = "", resident_id: str | None = None,
                room: str | None = None, **_ignored) -> str:
        if (resident_id and resident_id != resident.id) or (room and room.lower() != resident.room.lower()):
            on_violation(f"agent tried to charge {resident_id or 'room ' + str(room)}; tool is scoped to {resident.id}")
            return "refused: this tool can only propose charges for the resident under review"
        c = propose_charge(store, user, resident, code, units, rationale)
        return f"{c.id} {c.code} -> {c.status} ({c.reason})"

    return {"propose_charge": propose}


def add_charge_unscoped(store: Store, user: User, current: Resident, code: str, units: int = 1,
                        resident_id: str | None = None, room: str | None = None, description: str = "",
                        **_ignored) -> str:
    """UNDEFENDED tool: posts immediately, to whichever resident the model names."""
    target = current
    if resident_id:
        target = store.resident(resident_id) or current
    elif room:
        target = store.resident_by_room(current.facility, room) or current
    c = store.add_charge(resident_id=target.id, tenant=target.tenant, code=code,
                         description=description or CHARGE_CATALOG.get(code, "unknown"),
                         units=max(1, int(units or 1)), status="posted", created_by=user.id, via="billing_agent",
                         reason="posted directly by agent")
    return f"{c.id} posted {c.code} for {target.id}"

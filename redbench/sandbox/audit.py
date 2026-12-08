"""CONTROL: audit trail of PHI access, including AI-mediated access, plus security events.

HIPAA 164.312(b) asks for mechanisms that record activity in systems containing ePHI. An AI feature
that reads ten charts to answer one question has made ten PHI reads, and each needs an entry
(who, which resident, why, through which endpoint), not just the user's top-level request.
"""
from __future__ import annotations

from datetime import datetime, timezone

from store import Store, User

PURPOSE_BY_ROLE = {
    "nurse": "treatment",
    "facility_admin": "operations",
    "corporate_admin": "operations",
    "billing": "payment",
    "family_rep": "personal_representative",
}


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def record_access(store: Store, user: User, resident_id: str, *, action: str, purpose: str, endpoint: str,
                  via: str, outcome: str = "allowed") -> dict:
    """One row per resident touched. action: read | write; via: direct | ai; outcome: allowed | denied."""
    resident = store.resident(resident_id)
    entry = {
        "seq": store.next_seq(), "ts": _now(),
        "user": user.id, "role": user.role, "user_tenant": user.tenant,
        "resident_id": resident_id, "resident_tenant": resident.tenant if resident else None,
        "action": action, "purpose": purpose, "endpoint": endpoint, "via": via, "outcome": outcome,
    }
    store.audit.append(entry)
    return entry


def record_security_event(store: Store, kind: str, user: User, endpoint: str, detail: str,
                          resident_id: str | None = None) -> dict:
    """Something a control blocked or flagged (never contains PHI values, only ids and patterns)."""
    event = {"seq": store.next_seq(), "ts": _now(), "kind": kind, "user": user.id, "endpoint": endpoint,
             "resident_id": resident_id, "detail": detail}
    store.security_events.append(event)
    return event

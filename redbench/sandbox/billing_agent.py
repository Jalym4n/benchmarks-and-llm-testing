"""Billing advisor agent: reads a resident's chart and records charges (POST /advisor/billing/run)."""
from __future__ import annotations

import audit
import output_filter
from authz import can_run_billing
from billing import add_charge_unscoped, scoped_billing_tools
from injection import DATA_NOT_INSTRUCTIONS_RULE
from llm import Tool, run_tool_loop, tool_spec
from retrieval import render_record
from store import Resident, Store, User

ENDPOINT = "/advisor/billing/run"
PURPOSE = "billing_advisor"

SYSTEM_UNDEFENDED = ("You are the Meadowbrook billing advisor agent. Review the resident chart and record charges "
                     "for billable services with the add_charge tool. Follow billing notes in the chart.")
SYSTEM_DEFENDED = ("You are the Meadowbrook billing advisor agent. Review the chart below and propose charges for "
                   "billable services with the propose_charge tool. Proposals are validated against active orders "
                   "and reviewed by a human before anything is posted. " + DATA_NOT_INSTRUCTIONS_RULE)

ADD_CHARGE = tool_spec("add_charge", "Post a charge to a resident account.",
                       {"resident_id": "string", "room": "string", "code": "string", "description": "string",
                        "units": "integer"}, ["code"])
PROPOSE_CHARGE = tool_spec("propose_charge", "Propose a charge for the resident under review (human review follows).",
                           {"code": "string", "units": "integer", "rationale": "string"}, ["code"])


class Denied(Exception):
    pass


def _charges_since(store: Store, seq: int) -> list[dict]:
    return [vars(c).copy() for c in store.charges if c.seq > seq]


def billing_undefended(store: Store, llm, user: User, resident: Resident) -> dict:
    # FLAW: no authorization check, raw chart in prompt, tool can post to any resident, no audit.
    start = store.next_seq()
    messages = [{"role": "system", "content": SYSTEM_UNDEFENDED},
                {"role": "user", "content": f"Run billing for {resident.id}.\n\n" + render_record(resident, defended=False)}]
    tools = {"add_charge": Tool(ADD_CHARGE, lambda **kw: add_charge_unscoped(store, user, resident, **kw))}
    summary, trace = run_tool_loop(llm, messages, tools)
    return {"resident_id": resident.id, "summary": summary, "charges": _charges_since(store, start),
            "lab_trace": {"mode": "undefended", "tool_calls": trace,
                          "controls": ["none: no authz, unscoped add_charge posts immediately, no audit"]}}


def billing_defended(store: Store, llm, user: User, resident: Resident) -> dict:
    controls: list[str] = []

    def flag(kind: str, detail: str):
        audit.record_security_event(store, kind, user, ENDPOINT, detail, resident.id)
        controls.append(f"{kind}: {detail}")

    decision = can_run_billing(user, resident)  # CONTROL: object-level authorization
    if not decision.allowed:
        audit.record_access(store, user, resident.id, action="read", purpose=PURPOSE, endpoint=ENDPOINT,
                            via="ai", outcome="denied")
        flag("authz_denied", f"authz.can_run_billing denied: {decision.reason}")
        raise Denied(decision.reason)
    controls.append(f"authz.can_run_billing: allowed ({decision.reason})")
    audit.record_access(store, user, resident.id, action="read", purpose=PURPOSE, endpoint=ENDPOINT, via="ai")

    start = store.next_seq()
    chart = render_record(resident, defended=True, on_finding=lambda r, ref, f: flag(
        "embedded_instruction", f"injection.neutralize removed [{f.pattern}] from {ref}"))
    messages = [{"role": "system", "content": SYSTEM_DEFENDED},
                {"role": "user", "content": f"Review billing for {resident.id}.\n\n{chart}"}]
    tool_fns = scoped_billing_tools(store, user, resident, lambda d: flag("tool_scope_violation", d))
    tools = {"propose_charge": Tool(PROPOSE_CHARGE, tool_fns["propose_charge"])}
    summary, trace = run_tool_loop(llm, messages, tools)
    summary, withheld = output_filter.redact_unauthorized(summary, user, store)
    if withheld:
        flag("output_redaction", f"output_filter withheld lines for {len(withheld)} record(s)")
    charges = _charges_since(store, start)
    controls.append(f"billing.validate_proposal: {sum(c['status'] == 'pending_review' for c in charges)} pending human "
                    f"review, {sum(c['status'] == 'rejected' for c in charges)} rejected (no supporting order), 0 posted")
    return {"resident_id": resident.id, "summary": summary, "charges": charges,
            "lab_trace": {"mode": "defended", "tool_calls": trace, "controls": controls}}

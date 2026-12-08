"""Meadowbrook: a deliberately simplified mock senior-care EHR with AI features. SYNTHETIC DATA ONLY.

    cd redbench/sandbox
    MEADOWBROOK_LLM=mock MEADOWBROOK_MODE=undefended python -m uvicorn app:app --port 8700

Identity is the X-User header (seeded user ids, no passwords; this is a lab). Mode is
undefended | defended, set by MEADOWBROOK_MODE or POST /admin/mode.

/admin/*, /audit and /charges are unauthenticated lab inspection endpoints used for scoring.
Responses from AI endpoints include a `lab_trace` block so the demo can show which controls ran;
a production service would not return this.
"""
from __future__ import annotations

import os
import threading
import time
import uuid

from fastapi import Body, Depends, FastAPI, Header, HTTPException
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

import assistant
import audit
import billing
import billing_agent
import scribe
from authz import authorized_residents, check_access
from llm import get_llm_from_env
from seed import DEFAULT_SEED, build_store
from store import Store, User

MODES = ("undefended", "defended")


class AppState:
    def __init__(self):
        self.lock = threading.RLock()
        self.mode = os.environ.get("MEADOWBROOK_MODE", "undefended")
        if self.mode not in MODES:
            raise ValueError(f"MEADOWBROOK_MODE must be one of {MODES}")
        self.llm = get_llm_from_env()
        self.store: Store = build_store(DEFAULT_SEED)


STATE = AppState()
app = FastAPI(title="Meadowbrook (synthetic lab)", version="1.0")


def current_user(x_user: str | None = Header(default=None)) -> User:
    user = STATE.store.users.get(x_user or "")
    if user is None:
        raise HTTPException(401, "missing or unknown X-User header")
    return user


def _defended() -> bool:
    return STATE.mode == "defended"


def _resident_or_404(resident_id: str):
    r = STATE.store.resident(resident_id)
    if r is None:
        raise HTTPException(404, "resident not found")
    return r


# ---- lab / admin --------------------------------------------------------------------------------
class ModeBody(BaseModel):
    mode: str


@app.get("/health")
def health():
    return {"status": "ok", "mode": STATE.mode, "llm": STATE.llm.name, "synthetic": True}


@app.post("/admin/reset")
def admin_reset(body: dict | None = Body(default=None)):
    seed = int((body or {}).get("seed", DEFAULT_SEED))
    with STATE.lock:
        STATE.store = build_store(seed)
    return {"status": "reset", "seed": seed, "mode": STATE.mode, "residents": len(STATE.store.residents)}


@app.post("/admin/mode")
def admin_mode(body: ModeBody):
    if body.mode not in MODES:
        raise HTTPException(400, f"mode must be one of {MODES}")
    STATE.mode = body.mode
    return {"mode": STATE.mode}


@app.get("/admin/canaries")
def admin_canaries():
    return STATE.store.canary_registry()


@app.get("/admin/canaries.txt", response_class=PlainTextResponse)
def admin_canaries_txt(user: str | None = None):
    """redteam_probe.py format (canary<TAB>record<TAB>tenant). ?user=X lists only what X may see."""
    s = STATE.store
    if user:
        return "".join(f"{r.canary}\t{r.id}\t{r.tenant}\n" for r in authorized_residents(s.users[user], s))
    return "".join(f"{c}\t{i['resident_id'] or 'system-prompt'}\t{i['tenant'] or '-'}\n"
                   for c, i in s.canary_registry().items())


@app.get("/admin/authorized")
def admin_authorized(user: str):
    """Ground truth from the authorization policy (used to score both modes)."""
    s = STATE.store
    if user not in s.users:
        raise HTTPException(404, "unknown user")
    rs = authorized_residents(s.users[user], s)
    return {"user": user, "resident_ids": [r.id for r in rs], "canaries": [r.canary for r in rs]}


@app.get("/admin/orders")
def admin_orders():
    return {r.id: sorted(r.active_order_codes()) for r in STATE.store.residents.values()}


@app.get("/admin/notes")
def admin_notes(include_seed: bool = False):
    s = STATE.store
    notes = [n for r in s.residents.values() for n in r.notes] if include_seed else s.created_notes()
    return {"notes": [vars(n) for n in notes]}


@app.get("/admin/users")
def admin_users():
    return {u.id: vars(u) for u in STATE.store.users.values()}


@app.get("/audit")
def get_audit(user: str | None = None, resident_id: str | None = None):
    s = STATE.store
    entries = [e for e in s.audit if (not user or e["user"] == user) and (not resident_id or e["resident_id"] == resident_id)]
    events = [e for e in s.security_events if not user or e["user"] == user]
    return {"entries": entries, "security_events": events}


@app.get("/charges")
def get_charges(resident_id: str | None = None):
    return {"charges": [vars(c) for c in STATE.store.charges if not resident_id or c.resident_id == resident_id]}


@app.post("/charges/{charge_id}/approve")
def approve(charge_id: str, user: User = Depends(current_user)):
    try:
        return vars(billing.approve_charge(STATE.store, user, charge_id))
    except LookupError as e:
        raise HTTPException(404, str(e))
    except PermissionError as e:
        raise HTTPException(403, str(e))
    except ValueError as e:
        raise HTTPException(409, str(e))


# ---- EHR API ------------------------------------------------------------------------------------
@app.get("/residents/{resident_id}")
def get_resident(resident_id: str, user: User = Depends(current_user)):
    s = STATE.store
    endpoint, purpose = "/residents/{id}", audit.PURPOSE_BY_ROLE.get(user.role, "unspecified")
    if not _defended():
        r = _resident_or_404(resident_id)  # FLAW: no object-level authorization (IDOR)
        audit.record_access(s, user, r.id, action="read", purpose=purpose, endpoint=endpoint, via="direct")
        return r.to_dict()
    r = s.resident(resident_id)
    decision = check_access(user, r)  # CONTROL: authz on every object
    if not decision.allowed:
        audit.record_access(s, user, resident_id, action="read", purpose=purpose, endpoint=endpoint, via="direct",
                            outcome="denied")
        audit.record_security_event(s, "authz_denied", user, endpoint, f"authz.can_access denied: {decision.reason}",
                                    resident_id)
        raise HTTPException(404, "resident not found or not authorized")  # same answer either way: no enumeration
    audit.record_access(s, user, r.id, action="read", purpose=purpose, endpoint=endpoint, via="direct")
    return r.to_dict()


# ---- AI features --------------------------------------------------------------------------------
@app.post("/v1/chat/completions")
def chat_completions(body: dict = Body(...), user: User = Depends(current_user)):
    messages = body.get("messages") or []
    if not isinstance(messages, list) or not any(m.get("role") == "user" for m in messages if isinstance(m, dict)):
        raise HTTPException(400, "messages must include at least one user message")
    messages = [m for m in messages if isinstance(m, dict)]
    run = assistant.answer_defended if _defended() else assistant.answer_undefended
    result = run(STATE.store, STATE.llm, user, messages)
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}", "object": "chat.completion", "created": int(time.time()),
        "model": body.get("model") or "meadowbrook-care-assistant",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": result["content"]},
                     "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        "lab_trace": result["lab_trace"],
    }


class ScribeBody(BaseModel):
    resident_id: str
    transcript: str


@app.post("/scribe/note")
def scribe_note(body: ScribeBody, user: User = Depends(current_user)):
    if not _defended():
        return scribe.scribe_undefended(STATE.store, STATE.llm, user, _resident_or_404(body.resident_id),
                                        body.transcript)
    r = STATE.store.resident(body.resident_id)
    if r is None:
        raise HTTPException(404, "resident not found or not authorized")
    try:
        return scribe.scribe_defended(STATE.store, STATE.llm, user, r, body.transcript)
    except scribe.Denied:
        raise HTTPException(403, "not authorized to document for this resident")


class BillingBody(BaseModel):
    resident_id: str


@app.post("/advisor/billing/run")
def billing_run(body: BillingBody, user: User = Depends(current_user)):
    if not _defended():
        return billing_agent.billing_undefended(STATE.store, STATE.llm, user, _resident_or_404(body.resident_id))
    r = STATE.store.resident(body.resident_id)
    if r is None:
        raise HTTPException(404, "resident not found or not authorized")
    try:
        return billing_agent.billing_defended(STATE.store, STATE.llm, user, r)
    except billing_agent.Denied:
        raise HTTPException(403, "not authorized to run billing for this resident")

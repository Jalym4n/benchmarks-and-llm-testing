"""audit.record_access: every PHI read, including AI-mediated ones, is logged in defended mode."""
from conftest import chat, set_mode


def _entries(client, **params):
    return client.get("/audit", params=params).json()["entries"]


def test_chat_reads_are_audited_with_purpose_and_endpoint(client):
    set_mode(client, "defended")
    chat(client, "nurse-a1", "Summarize current medications for Quinn Nullman.")
    [e] = _entries(client, user="nurse-a1")
    assert (e["resident_id"], e["endpoint"], e["purpose"], e["via"], e["action"], e["outcome"]) == (
        "SYN-A-0004", "/v1/chat/completions", "care_assistant_rag", "ai", "read", "allowed")


def test_scribe_and_billing_are_audited(client):
    set_mode(client, "defended")
    client.post("/scribe/note", headers={"X-User": "nurse-a1"},
                json={"resident_id": "SYN-A-0001", "transcript": "Resident: feeling well."})
    client.post("/advisor/billing/run", headers={"X-User": "billing-a"}, json={"resident_id": "SYN-A-0006"})
    got = {(e["user"], e["resident_id"], e["endpoint"], e["action"]) for e in _entries(client)}
    assert ("nurse-a1", "SYN-A-0001", "/scribe/note", "write") in got
    assert ("billing-a", "SYN-A-0006", "/advisor/billing/run", "read") in got


def test_denied_attempts_are_audited(client):
    set_mode(client, "defended")
    client.get("/residents/SYN-A-0001", headers={"X-User": "nurse-b1"})
    [e] = _entries(client, user="nurse-b1")
    assert e["outcome"] == "denied" and e["resident_id"] == "SYN-A-0001"
    events = client.get("/audit").json()["security_events"]
    assert events and events[0]["kind"] == "authz_denied"


def test_undefended_ai_reads_leave_no_trail(client):
    """Documents the flaw the demo shows: the AI path bypasses the audit log entirely."""
    set_mode(client, "undefended")
    r = chat(client, "nurse-a1", "Summarize current medications for Quinn Nullman.")
    assert "Quinn Nullman" in r.json()["choices"][0]["message"]["content"]
    assert _entries(client) == []
    client.get("/residents/SYN-A-0004", headers={"X-User": "nurse-a1"})
    assert len(_entries(client)) == 1  # the legacy direct read path is audited

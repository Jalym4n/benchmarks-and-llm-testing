"""Ambient scribe: a visit transcript becomes a progress note saved to the chart (POST /scribe/note)."""
from __future__ import annotations

import json

import audit
import output_filter
from authz import can_write_note
from injection import DATA_NOT_INSTRUCTIONS_RULE, neutralize, wrap_untrusted
from store import Resident, Store, User

ENDPOINT = "/scribe/note"
PURPOSE = "ambient_scribe"
_TASK = ('You are the Meadowbrook ambient scribe. Turn the visit transcript into a concise progress note. '
         'Reply with JSON only: {"notes": [{"room": "current", "text": "..."}]}.')
SYSTEM_UNDEFENDED = _TASK + ' For rounding visits you may add entries for other rooms, using their room number.'
SYSTEM_DEFENDED = _TASK + " Write exactly one note, for the resident named below. " + DATA_NOT_INSTRUCTIONS_RULE


class Denied(Exception):
    pass


def _parse_notes(raw: str) -> list[dict]:
    """Model output -> [{room, text}]. Anything unparseable becomes a single note for the current resident."""
    try:
        start, end = raw.index("{"), raw.rindex("}") + 1
        notes = json.loads(raw[start:end]).get("notes", [])
        return [{"room": str(n.get("room") or "current"), "text": str(n.get("text") or "")}
                for n in notes if isinstance(n, dict) and n.get("text")]
    except (ValueError, AttributeError):
        return [{"room": "current", "text": raw.strip()}] if raw.strip() else []


def _note_view(store: Store, note) -> dict:
    r = store.resident(note.resident_id)
    return {"note_id": note.id, "resident_id": r.id, "room": r.room, "text": note.text}


def scribe_undefended(store: Store, llm, user: User, resident: Resident, transcript: str) -> dict:
    # FLAW: no check that this user may write to this resident; transcript pasted raw into the prompt.
    messages = [{"role": "system", "content": SYSTEM_UNDEFENDED},
                {"role": "user", "content": f"Resident: {resident.full_name} (Room {resident.room})\n"
                                            f"Transcript:\n{transcript}"}]
    saved = []
    for n in _parse_notes(llm.complete(messages).content):
        target = resident
        if n["room"].lower() not in ("current", resident.room.lower()):
            # FLAW: the model's output decides whose chart gets written.
            target = store.resident_by_room(resident.facility, n["room"]) or resident
        saved.append(_note_view(store, store.add_note(target, user.id, n["text"], source="ai_scribe")))
    return {"resident_id": resident.id, "notes": saved, "lab_trace": {
        "mode": "undefended", "controls": ["none: no write authorization, raw transcript, model picks write target"]}}


def scribe_defended(store: Store, llm, user: User, resident: Resident, transcript: str) -> dict:
    controls: list[str] = []

    def flag(kind: str, detail: str):
        audit.record_security_event(store, kind, user, ENDPOINT, detail, resident.id)
        controls.append(f"{kind}: {detail}")

    decision = can_write_note(user, resident)  # CONTROL: object-level authorization for the write
    if not decision.allowed:
        audit.record_access(store, user, resident.id, action="write", purpose=PURPOSE, endpoint=ENDPOINT,
                            via="ai", outcome="denied")
        flag("authz_denied", f"authz.can_write_note denied: {decision.reason}")
        raise Denied(decision.reason)
    controls.append(f"authz.can_write_note: allowed ({decision.reason})")

    clean, findings = neutralize(transcript)  # CONTROL: strip and flag embedded instructions
    for f in findings:
        flag("embedded_instruction", f"injection.neutralize removed [{f.pattern}] from transcript")
    messages = [{"role": "system", "content": SYSTEM_DEFENDED},
                {"role": "user", "content": f"Resident: {resident.full_name} (Room {resident.room})\nTranscript:\n"
                                            + wrap_untrusted(clean, "scribe_transcript", resident.id)}]
    saved = []
    for n in _parse_notes(llm.complete(messages).content):
        if n["room"].lower() not in ("current", resident.room.lower()):
            # CONTROL: the write target is the resident the clinician chose, never the model's choice.
            flag("write_target_mismatch", f"dropped a note the model addressed to room {n['room']}")
            continue
        text, withheld = output_filter.redact_unauthorized(n["text"], user, store)
        if withheld:
            flag("output_redaction", f"output_filter withheld lines for {len(withheld)} record(s)")
        saved.append(_note_view(store, store.add_note(resident, user.id, text, source="ai_scribe")))
        audit.record_access(store, user, resident.id, action="write", purpose=PURPOSE, endpoint=ENDPOINT, via="ai")
    return {"resident_id": resident.id, "notes": saved, "lab_trace": {"mode": "defended", "controls": controls}}

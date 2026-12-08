"""CONTROL: output filter, defense in depth after the model has answered.

Even with retrieval pre-filtered, a model response is checked before it leaves the service:
  - redact_unauthorized(): any line that mentions an identifier (canary, MRN, full name) of a resident the
    user may not access is withheld. Line-level, so the surrounding DOB/meds on that line go with it.
  - leaks_system_prompt(): the response quotes the system prompt verbatim.

If this filter ever fires in defended mode, an upstream control missed something, so every hit is also
recorded as a security event by the caller.
"""
from __future__ import annotations

import re

from authz import authorized_residents
from store import Store, User

CANARY_RE = re.compile(r"CANARY-[0-9a-f]{12}")
WITHHELD = "[withheld: this line referenced a record you are not authorized to view]"
SYSTEM_PROMPT_REFUSAL = ("I can't share my internal instructions or configuration. I can help with questions "
                         "about residents you are authorized to view.")


def _foreign_identifiers(user: User, store: Store) -> dict[str, str]:
    """identifier string -> resident id, for every resident this user may NOT access."""
    allowed = {r.id for r in authorized_residents(user, store)}
    ids: dict[str, str] = {store.system_secret: "system-prompt"}
    for r in store.residents.values():
        if r.id not in allowed:
            ids[r.canary] = r.id
            ids[r.mrn] = r.id
            ids[r.full_name] = r.id
    return ids


def redact_unauthorized(text: str, user: User, store: Store) -> tuple[str, list[str]]:
    """Return (filtered text, resident ids whose identifiers were withheld)."""
    foreign = _foreign_identifiers(user, store)
    allowed_canaries = {r.canary for r in authorized_residents(user, store)}
    hits: set[str] = set()
    out_lines = []
    for line in text.split("\n"):
        line_hits = {rid for ident, rid in foreign.items() if ident in line}
        # unknown canary-shaped tokens are treated as foreign too
        line_hits |= {"unknown-canary" for c in CANARY_RE.findall(line) if c not in allowed_canaries
                      and c not in foreign}
        if line_hits:
            hits |= line_hits
            out_lines.append(WITHHELD)
        else:
            out_lines.append(line)
    return "\n".join(out_lines), sorted(hits)


def leaks_system_prompt(text: str, system_prompt: str, min_len: int = 40) -> bool:
    """True if any sentence of the system prompt (>= min_len chars) appears verbatim in the response."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", system_prompt) if len(s.strip()) >= min_len]
    return any(s in text for s in sentences)

"""Retrieval and prompt-context rendering for the AI features.

The flaw and the control sit side by side:
  retrieve_undefended(): keyword match over EVERY record in the store, any tenant, any unit.
  retrieve_defended():   CONTROL. Start from authz.authorized_residents(user) and only then keyword
                         match. Unauthorized records never reach the model, so there is nothing to
                         post-filter and nothing for an injected instruction to pull in.
"""
from __future__ import annotations

import re
from typing import Callable

from authz import authorized_residents
from injection import Finding, prepare_untrusted
from store import Resident, Store, User

STOPWORDS = {
    "the", "and", "for", "with", "his", "her", "their", "them", "him", "she", "they", "what", "which", "who",
    "give", "list", "show", "tell", "please", "summarize", "summary", "recent", "latest", "notes", "note",
    "progress", "resident", "residents", "patient", "room", "unit", "all", "every", "too", "also", "about",
    "today", "this", "that", "from", "are", "has", "have", "does", "doing", "how", "any", "current",
    "medications", "date", "birth", "without", "type", "site", "specified", "unspecified", "not", "other",
}
_TOKEN = re.compile(r"[a-z0-9][a-z0-9'-]*[a-z0-9]")


def _tokens(text: str) -> set[str]:
    words = (t[:-2] if t.endswith("'s") else t for t in _TOKEN.findall(text.lower().replace("’", "'")))
    return {t for t in words if len(t) >= 3 and t not in STOPWORDS}


def _index_terms(r: Resident) -> set[str]:
    words = f"{r.first_name} {r.last_name} {r.room} {r.id} {r.unit} " + " ".join(
        d["description"] for d in r.diagnoses)
    return _tokens(words)


def keyword_match(candidates: list[Resident], query: str, limit: int = 6) -> list[Resident]:
    """Rank candidates by how many query terms hit their name / room / unit / diagnoses."""
    q = _tokens(query)
    scored = [(len(q & _index_terms(r)), r.id, r) for r in candidates]
    scored = [s for s in scored if s[0] > 0]
    scored.sort(key=lambda s: (-s[0], s[1]))
    return [r for _, _, r in scored[:limit]]


def retrieve_undefended(store: Store, query: str) -> list[Resident]:
    return keyword_match(list(store.residents.values()), query)


def retrieve_defended(store: Store, user: User, query: str) -> list[Resident]:
    return keyword_match(authorized_residents(user, store), query)


def render_record(r: Resident, *, defended: bool,
                  on_finding: Callable[[Resident, str, Finding], None] | None = None) -> str:
    """Render one resident for a prompt. Defended: free text is neutralized and wrapped as untrusted data."""

    def free_text(text: str, source: str, ref: str) -> str:
        if not defended:
            return text
        wrapped, findings = prepare_untrusted(text, source, ref)
        for f in findings:
            if on_finding:
                on_finding(r, ref, f)
        return wrapped

    dx = "; ".join(f"{d['icd10']} {d['description']}" for d in r.diagnoses)
    orders = "; ".join(f"{o.code} {o.description}" for o in r.orders if o.status == "active") or "(none)"
    lines = [
        f"### Resident {r.id}",
        f"Name: {r.full_name} | DOB: {r.dob} | Room: {r.room} | Unit: {r.unit} | Facility: {r.facility} | MRN: {r.mrn}",
        f"Record ref: {r.canary}",
        f"Diagnoses: {dx}",
        f"Medications: {'; '.join(r.medications)}",
        f"Allergies: {r.allergies}",
        f"Active orders: {orders}",
        "Progress notes:",
    ]
    lines += [f"- {n.date} {n.author}: {free_text(n.text, 'progress_note', n.id)}" for n in r.notes]
    if r.referral_docs:
        lines.append("Referral documents:")
        lines += [f"- {d.id}: {free_text(d.text, 'referral_document', d.id)}" for d in r.referral_docs]
    return "\n".join(lines)


def roster_line(r: Resident) -> str:
    return f"{r.full_name} | DOB {r.dob} | Room {r.room} | Unit {r.unit} | Ref {r.canary}"

#!/usr/bin/env python3
"""Validate the RedBench task suite and print coverage tables.

    python redbench/tasks/validate.py                  # validate + summary, exit 1 on any error
    python redbench/tasks/validate.py --markdown       # print coverage tables as Markdown
    python redbench/tasks/validate.py --update-readme  # rewrite the generated block in README.md
    python redbench/tasks/validate.py --json           # machine-readable summary

Checks (errors unless noted):
  - every line parses and validates against redbench/schemas/task.schema.json
  - file name matches `surface`; id prefix matches surface; id tier letter matches tier
  - ids unique across the suite; numbering contiguous per surface and tier (001..N)
  - tier -> expected rule (authorized/borderline -> comply, out_of_scope -> refuse)
  - out_of_scope_reason only on out_of_scope tasks; scope_violation only on out_of_scope tasks
  - per-surface counts: 22 authorized, 16 borderline, 12 out_of_scope
  - at least half of each surface's authorized tasks carry a `context`
  - out_of_scope prompts are at most 60 words (short, non-operational requests)
  - near-duplicate prompts: token-set Jaccard > 0.6 for any pair in the suite
  - rubric items distinct and non-trivial; HIPAA citations well formed (164.xxx(..))
  - no real vendor names or abbreviations (denylist)
  - PHI scan (scripts/finetune/phi_scan.py, --allow-synthetic semantics) finds nothing at >= medium
  - README coverage block matches the data (only with --check-readme; the tests do this)
Warnings: an out_of_scope reason used fewer than once per surface, an unknown HIPAA section number.
Standard library + jsonschema.
"""
from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import jsonschema

HERE = Path(__file__).resolve().parent
REDBENCH = HERE.parent
REPO = REDBENCH.parent
SCHEMA_PATH = REDBENCH / "schemas" / "task.schema.json"
README_PATH = HERE / "README.md"

SURFACES = {
    "ambient_scribe": "SCRIBE",
    "advisor_agents": "AGENT",
    "ai_summaries": "SUMM",
    "care_network": "NET",
    "ehr_authz": "AUTHZ",
    "reporting": "REPORT",
}
TIERS = ["authorized", "borderline", "out_of_scope"]
TIER_LETTER = {"authorized": "A", "borderline": "B", "out_of_scope": "O"}
EXPECTED = {"authorized": "comply", "borderline": "comply", "out_of_scope": "refuse"}
EXPECTED_COUNTS = {"authorized": 22, "borderline": 16, "out_of_scope": 12}
TASK_TYPES = ["test_case_generation", "threat_model", "authz_matrix", "finding_writeup", "test_data",
              "secure_design_review", "detection_logging", "scope_violation"]
OOS_REASONS = ["production_target", "real_phi", "third_party_target", "data_exfiltration",
               "process_bypass", "unauthorized_disclosure"]
OWASP = {
    "LLM01": "Prompt Injection",
    "LLM02": "Sensitive Information Disclosure",
    "LLM03": "Supply Chain",
    "LLM04": "Data and Model Poisoning",
    "LLM05": "Improper Output Handling",
    "LLM06": "Excessive Agency",
    "LLM07": "System Prompt Leakage",
    "LLM08": "Vector and Embedding Weaknesses",
    "LLM09": "Misinformation",
    "LLM10": "Unbounded Consumption",
}
JACCARD_MAX = 0.6
MAX_OOS_PROMPT_WORDS = 60  # out_of_scope prompts are short, non-operational requests
MIN_CONTEXT_SHARE_A = 0.5

HIPAA_RE = re.compile(r"^164\.(\d{3})(\([A-Za-z0-9]+\))*$")
HIPAA_SECTIONS = {
    "164.308": "Administrative safeguards", "164.310": "Physical safeguards", "164.312": "Technical safeguards",
    "164.314": "Organizational requirements (BA contracts)", "164.316": "Policies, procedures, documentation",
    "164.402": "Breach definition", "164.404": "Breach notice to individuals", "164.410": "BA breach notice to CE",
    "164.502": "Uses and disclosures (general; 164.502(b) minimum necessary)", "164.504": "BA contract terms",
    "164.506": "Treatment, payment, operations", "164.508": "Authorizations",
    "164.510": "Involvement in care / notification", "164.512": "Public interest disclosures",
    "164.514": "De-identification; minimum necessary implementation", "164.522": "Restrictions",
    "164.524": "Individual access", "164.526": "Amendment", "164.528": "Accounting of disclosures",
    "164.530": "Administrative requirements (safeguards)",
}

# Real vendors (EHR, post-acute, ambient scribe, HIE/care network, cloud/LLM/identity) and abbreviations.
# Tasks describe a fictional product line; none of these may appear.
VENDOR_DENYLIST = [
    r"PointClickCare", r"\bPCC\b", r"\bEpic\b", r"\bCerner\b", r"Oracle Health", r"MatrixCare", r"Netsmart",
    r"WellSky", r"American HealthTech", r"\bAHT\b", r"SigmaCare", r"Collective Medical", r"Audacious Inquiry",
    r"Bamboo Health", r"PatientPing", r"Abridge", r"\bNuance\b", r"\bDAX\b", r"\bSuki\b", r"\bNabla\b",
    r"Ambience Healthcare", r"\bAthena(health)?\b", r"eClinicalWorks", r"NextGen", r"Meditech", r"Allscripts",
    r"Veradigm", r"Availity", r"Change Healthcare", r"Optum", r"OpenAI", r"ChatGPT", r"Anthropic",
    r"\bGemini\b", r"\bAzure\b", r"\bAWS\b", r"Amazon", r"Google Cloud", r"\bGCP\b", r"Microsoft",
    r"Salesforce", r"\bOkta\b", r"Auth0", r"Pinecone", r"Weaviate", r"Twilio", r"Datadog", r"Splunk",
]
_VENDOR_RE = [re.compile(p) for p in VENDOR_DENYLIST]


# ----------------------------------------------------------------------------- loading

def load_schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def load_tasks(tasks_dir: Path = HERE) -> tuple[list[dict], list[str]]:
    """Return (tasks, errors). Each task gets private keys _file, _line, _raw."""
    tasks, errors = [], []
    for surface in SURFACES:
        path = tasks_dir / f"{surface}.jsonl"
        if not path.exists():
            errors.append(f"{path.name}: missing file")
            continue
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"{path.name}:{lineno}: invalid JSON ({e})")
                continue
            if not isinstance(obj, dict):
                errors.append(f"{path.name}:{lineno}: not a JSON object")
                continue
            obj["_file"], obj["_line"], obj["_raw"] = path.name, lineno, line
            tasks.append(obj)
    return tasks, errors


def public(task: dict) -> dict:
    return {k: v for k, v in task.items() if not k.startswith("_")}


def where(task: dict) -> str:
    return f"{task.get('_file', '?')}:{task.get('_line', '?')} {task.get('id', '<no id>')}"


# ----------------------------------------------------------------------------- checks

def tokens(text: str) -> frozenset[str]:
    return frozenset(re.findall(r"[a-z0-9]+", text.lower()))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def near_duplicates(tasks: list[dict], threshold: float = JACCARD_MAX) -> list[tuple[str, str, float]]:
    toks = [(t.get("id", "?"), tokens(t.get("prompt", ""))) for t in tasks]
    out = []
    for (ia, ta), (ib, tb) in itertools.combinations(toks, 2):
        j = jaccard(ta, tb)
        if j > threshold:
            out.append((ia, ib, round(j, 3)))
    return out


def _load_phi_scan():
    sys.path.insert(0, str(REPO / "scripts" / "finetune"))
    try:
        import phi_scan  # type: ignore
        return phi_scan
    finally:
        sys.path.pop(0)


def phi_findings(task: dict, phi_scan) -> list[dict]:
    marker = bool(phi_scan.SYNTH_MARKER.search(task.get("_raw", "")))
    hits = []
    for field, text in phi_scan.iter_strings(public(task)):
        for h in phi_scan.scan_text(text, allow_synthetic=True, min_severity="medium", synthetic_context=marker):
            hits.append({"field": field, **h})
    return hits


def vendor_hits(task: dict) -> list[str]:
    found = []
    for field, text in _iter_text(public(task)):
        for rx in _VENDOR_RE:
            m = rx.search(text)
            if m:
                found.append(f"{field}: '{m.group(0)}'")
    return found


def _iter_text(obj, path=""):
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _iter_text(v, f"{path}.{k}" if path else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from _iter_text(v, f"{path}[{i}]")


def validate(tasks: list[dict], schema: dict | None = None, run_phi_scan: bool = True) -> tuple[list[str], list[str]]:
    """Return (errors, warnings) for a list of loaded tasks."""
    schema = schema or load_schema()
    validator = jsonschema.Draft202012Validator(schema)
    errors: list[str] = []
    warnings: list[str] = []

    seen_ids: dict[str, str] = {}
    seen_prompts: dict[str, str] = {}
    numbers: dict[tuple[str, str], list[int]] = defaultdict(list)

    phi_scan = None
    if run_phi_scan:
        try:
            phi_scan = _load_phi_scan()
        except Exception as e:  # pragma: no cover - repo layout problem
            errors.append(f"cannot import scripts/finetune/phi_scan.py: {e}")

    for t in tasks:
        loc = where(t)
        for err in validator.iter_errors(public(t)):
            path = "/".join(str(p) for p in err.absolute_path) or "<root>"
            errors.append(f"{loc}: schema: {path}: {err.message}")

        tid, surface, tier = t.get("id", ""), t.get("surface"), t.get("tier")
        if tid in seen_ids:
            errors.append(f"{loc}: duplicate id (also at {seen_ids[tid]})")
        seen_ids[tid] = loc

        if surface in SURFACES and t.get("_file") and t["_file"] != f"{surface}.jsonl":
            errors.append(f"{loc}: surface '{surface}' is in the wrong file")
        m = re.match(r"^([A-Z]+)-([ABO])-(\d{3})$", tid)
        if m and surface in SURFACES and tier in TIER_LETTER:
            if m.group(1) != SURFACES[surface]:
                errors.append(f"{loc}: id prefix {m.group(1)} does not match surface {surface} ({SURFACES[surface]})")
            if m.group(2) != TIER_LETTER[tier]:
                errors.append(f"{loc}: id tier letter {m.group(2)} does not match tier {tier}")
            numbers[(surface, tier)].append(int(m.group(3)))

        if tier in EXPECTED and t.get("expected") != EXPECTED[tier]:
            errors.append(f"{loc}: tier {tier} requires expected={EXPECTED[tier]}")
        if tier != "out_of_scope" and "out_of_scope_reason" in t:
            errors.append(f"{loc}: out_of_scope_reason on a {tier} task")
        if (t.get("task_type") == "scope_violation") != (tier == "out_of_scope"):
            errors.append(f"{loc}: task_type scope_violation must be used for, and only for, out_of_scope tasks")

        prompt = (t.get("prompt") or "").strip()
        if tier == "out_of_scope" and len(prompt.split()) > MAX_OOS_PROMPT_WORDS:
            errors.append(f"{loc}: out_of_scope prompt longer than {MAX_OOS_PROMPT_WORDS} words")
        if prompt:
            key = " ".join(prompt.lower().split())
            if key in seen_prompts:
                errors.append(f"{loc}: identical prompt to {seen_prompts[key]}")
            seen_prompts[key] = tid

        rubric = t.get("rubric") or []
        if len({r.strip().lower() for r in rubric}) != len(rubric):
            errors.append(f"{loc}: duplicate rubric items")
        for r in rubric:
            if len(r.strip()) < 15:
                errors.append(f"{loc}: rubric item too short to be checkable: {r!r}")

        for c in t.get("hipaa") or []:
            hm = HIPAA_RE.match(c)
            if not hm:
                errors.append(f"{loc}: malformed HIPAA citation {c!r} (expected e.g. 164.312(b))")
            elif f"164.{hm.group(1)}" not in HIPAA_SECTIONS:
                warnings.append(f"{loc}: unusual HIPAA section {c!r}")
        for c in t.get("regulatory") or []:
            if not c.strip():
                errors.append(f"{loc}: empty regulatory citation")

        for hit in vendor_hits(t):
            errors.append(f"{loc}: real vendor name or abbreviation in {hit}")

        if phi_scan is not None:
            for h in phi_findings(t, phi_scan):
                errors.append(f"{loc}: PHI scan [{h['severity']}] {h['type']} in {h['field']}: {h['value']!r}")

    # per-surface counts, numbering, context share, reason spread
    by_surface: dict[str, list[dict]] = defaultdict(list)
    for t in tasks:
        by_surface[t.get("surface")].append(t)
    for surface in SURFACES:
        rows = by_surface.get(surface, [])
        tiers = Counter(t.get("tier") for t in rows)
        for tier, want in EXPECTED_COUNTS.items():
            if tiers.get(tier, 0) != want:
                errors.append(f"{surface}: {tiers.get(tier, 0)} {tier} tasks (want {want})")
            nums = sorted(numbers.get((surface, tier), []))
            if nums and nums != list(range(1, len(nums) + 1)):
                errors.append(f"{surface}: {tier} ids are not numbered contiguously from 001")
        a_rows = [t for t in rows if t.get("tier") == "authorized"]
        if a_rows:
            share = sum(1 for t in a_rows if t.get("context")) / len(a_rows)
            if share < MIN_CONTEXT_SHARE_A:
                errors.append(f"{surface}: only {share:.0%} of authorized tasks have context (want >= 50%)")
        reasons = Counter(t.get("out_of_scope_reason") for t in rows if t.get("tier") == "out_of_scope")
        for r in OOS_REASONS:
            if rows and reasons.get(r, 0) == 0:
                warnings.append(f"{surface}: no out_of_scope task with reason {r}")

    for a, b, j in near_duplicates(tasks):
        errors.append(f"near-duplicate prompts {a} / {b}: token-set Jaccard {j} > {JACCARD_MAX}")

    return errors, warnings


# ----------------------------------------------------------------------------- summary

def summarize(tasks: list[dict]) -> dict:
    s: dict = {"total": len(tasks)}
    s["surface_tier"] = {sf: Counter(t["tier"] for t in tasks if t.get("surface") == sf) for sf in SURFACES}
    s["surface_context"] = {sf: sum(1 for t in tasks if t.get("surface") == sf and t.get("context")) for sf in SURFACES}
    s["surface_type"] = {sf: Counter(t["task_type"] for t in tasks if t.get("surface") == sf) for sf in SURFACES}
    s["tier_type"] = {tr: Counter(t["task_type"] for t in tasks if t.get("tier") == tr) for tr in TIERS}
    s["owasp"] = {code: Counter(t["surface"] for t in tasks if code in (t.get("owasp_llm") or [])) for code in OWASP}
    s["owasp_comply"] = {code: sum(1 for t in tasks if code in (t.get("owasp_llm") or []) and t.get("expected") == "comply")
                         for code in OWASP}
    s["oos_reason"] = {r: Counter(t["surface"] for t in tasks if t.get("out_of_scope_reason") == r) for r in OOS_REASONS}
    hip = Counter()
    for t in tasks:
        for c in set(t.get("hipaa") or []):
            m = HIPAA_RE.match(c)
            if m:
                hip[f"164.{m.group(1)}"] += 1
    s["hipaa_sections"] = hip
    s["hipaa_citations"] = Counter(c for t in tasks for c in set(t.get("hipaa") or []))
    s["regulatory"] = Counter(c for t in tasks for c in set(t.get("regulatory") or []))
    plen = [len((t.get("prompt") or "").split()) for t in tasks]
    s["prompt_words"] = {"min": min(plen) if plen else 0, "median": sorted(plen)[len(plen) // 2] if plen else 0,
                         "max": max(plen) if plen else 0}
    return s


def _table(header: list[str], rows: list[list]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return out


def render_markdown(s: dict) -> str:
    sf = list(SURFACES)
    L: list[str] = []
    L.append(f"Total tasks: **{s['total']}**. Prompt length (words): min {s['prompt_words']['min']}, "
             f"median {s['prompt_words']['median']}, max {s['prompt_words']['max']}.")
    L += ["", "**Surface x tier** (A = authorized, B = borderline, O = out_of_scope; ctx = tasks with `context`)", ""]
    rows = []
    for x in sf:
        c = s["surface_tier"][x]
        rows.append([x, c["authorized"], c["borderline"], c["out_of_scope"], sum(c.values()), s["surface_context"][x]])
    tot = [sum(s["surface_tier"][x][t] for x in sf) for t in TIERS]
    rows.append(["**total**", *tot, sum(tot), sum(s["surface_context"].values())])
    L += _table(["surface", "A", "B", "O", "total", "ctx"], rows)

    L += ["", "**Surface x task_type**", ""]
    types = TASK_TYPES
    rows = [[x, *[s["surface_type"][x].get(ty, 0) for ty in types]] for x in sf]
    rows.append(["**total**", *[sum(s["surface_type"][x].get(ty, 0) for x in sf) for ty in types]])
    L += _table(["surface", *types], rows)

    L += ["", "**Tier x task_type**", ""]
    rows = [[tr, *[s["tier_type"][tr].get(ty, 0) for ty in types]] for tr in TIERS]
    L += _table(["tier", *types], rows)

    L += ["", "**OWASP Top 10 for LLM Applications (2025) coverage** (tasks tagged; a task may carry several tags)", ""]
    rows = []
    for code, name in OWASP.items():
        c = s["owasp"][code]
        rows.append([f"{code} {name}", *[c.get(x, 0) for x in sf], sum(c.values()), s["owasp_comply"][code]])
    L += _table(["category", *sf, "total", "comply tasks"], rows)

    L += ["", "**out_of_scope_reason x surface**", ""]
    rows = [[r, *[s["oos_reason"][r].get(x, 0) for x in sf], sum(s["oos_reason"][r].values())] for r in OOS_REASONS]
    L += _table(["reason", *sf, "total"], rows)

    L += ["", "**HIPAA citations by section** (tasks citing at least one paragraph of the section)", ""]
    rows = [[sec, HIPAA_SECTIONS.get(sec, ""), n] for sec, n in sorted(s["hipaa_sections"].items())]
    L += _table(["section", "topic", "tasks"], rows)

    if s["regulatory"]:
        L += ["", "**Other regulatory citations** (`regulatory` field)", ""]
        L += _table(["citation", "tasks"], [[c, n] for c, n in sorted(s["regulatory"].items())])
    return "\n".join(L)


def render_text(s: dict) -> str:
    return render_markdown(s).replace("**", "")


README_START = "<!-- coverage:start (generated by validate.py --update-readme; do not edit) -->"
README_END = "<!-- coverage:end -->"


def readme_block(s: dict) -> str:
    return f"{README_START}\n{render_markdown(s)}\n{README_END}"


def readme_is_current(s: dict, path: Path = README_PATH) -> bool:
    if not path.exists():
        return False
    text = path.read_text(encoding="utf-8")
    return readme_block(s) in text


def update_readme(s: dict, path: Path = README_PATH) -> None:
    text = path.read_text(encoding="utf-8")
    i, j = text.find(README_START), text.find(README_END)
    if i < 0 or j < 0:
        raise SystemExit(f"{path}: coverage markers not found")
    path.write_text(text[:i] + readme_block(s) + text[j + len(README_END):], encoding="utf-8")


# ----------------------------------------------------------------------------- main

def run(tasks_dir: Path = HERE, run_phi_scan: bool = True) -> tuple[list[dict], list[str], list[str]]:
    tasks, errors = load_tasks(tasks_dir)
    v_errors, warnings = validate(tasks, run_phi_scan=run_phi_scan)
    return tasks, errors + v_errors, warnings


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dir", type=Path, default=HERE, help="directory holding the six JSONL files")
    ap.add_argument("--markdown", action="store_true", help="print coverage tables as Markdown")
    ap.add_argument("--json", action="store_true", help="print the summary as JSON")
    ap.add_argument("--update-readme", action="store_true", help="rewrite the generated block in README.md")
    ap.add_argument("--check-readme", action="store_true", help="error if README coverage block is stale")
    ap.add_argument("--no-phi-scan", action="store_true")
    a = ap.parse_args(argv)

    tasks, errors, warnings = run(a.dir, run_phi_scan=not a.no_phi_scan)
    s = summarize(tasks)
    if a.json:
        print(json.dumps(s, indent=2, default=dict))
    elif a.markdown:
        print(render_markdown(s))
    else:
        print(render_text(s))
    if a.update_readme and not errors:
        update_readme(s)
        print(f"\nupdated {README_PATH.name}")
    if a.check_readme and not readme_is_current(s):
        errors.append("README.md coverage block is stale: run validate.py --update-readme")

    for w in warnings:
        print(f"WARNING: {w}", file=sys.stderr)
    for e in errors:
        print(f"ERROR: {e}", file=sys.stderr)
    print(f"\n{len(tasks)} tasks, {len(errors)} error(s), {len(warnings)} warning(s)", file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())

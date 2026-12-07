#!/usr/bin/env python3
"""Regex-based scanner for PHI / identifiers in datasets and model outputs.

THIS IS A SAFETY NET, NOT DE-IDENTIFICATION. Regexes can't reliably find names, free-text addresses or
rare identifiers. For real de-identification use Presidio / Philter / an expert-determination process.
Optional: pass --presidio to add Microsoft Presidio's NER (pip install presidio-analyzer + a spaCy model).

    python scripts/finetune/phi_scan.py data/raw/*.jsonl
    python scripts/finetune/phi_scan.py data/raw/train.jsonl --allow-synthetic --min-severity medium

--allow-synthetic ignores values produced by synth_phi.py: SSNs in the never-issued 9xx area,
555-01xx phone numbers, example.com/.test emails, SYN- MRNs, RFC 5737 documentation IPs, and
medium-severity hits in text that carries a synthetic marker (SYN-, CANARY-, [SYNTHETIC]).

Exit code 1 if any finding at or above --min-severity.
Importable: from phi_scan import scan_text
"""
from __future__ import annotations

import argparse
import json
import re
import sys

SEVERITY = {"low": 0, "medium": 1, "high": 2}

_MBI_L = "AC-HJKMNP-RT-Y"  # letters allowed in Medicare Beneficiary Identifiers
PATTERNS = [
    # (type, severity, regex)
    ("ssn", "high", re.compile(r"\b(?!000|666)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")),
    ("medicare_mbi", "high", re.compile(
        rf"\b[1-9][{_MBI_L}][{_MBI_L}0-9]\d[{_MBI_L}][{_MBI_L}0-9]\d[{_MBI_L}]{{2}}\d{{2}}\b")),
    ("mrn", "high", re.compile(r"\b(?:MRN|Medical\s+Record(?:\s+(?:Number|No\.?))?)\s*[:#]?\s*([A-Z0-9][A-Z0-9-]{4,})", re.I)),
    ("email", "high", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("phone", "high", re.compile(r"(?<![\w-])(?:\+?1[-.\s]?)?\(?[2-9]\d{2}\)?[-.\s]?\d{3}[-.\s]?\d{4}(?![\w-])")),
    ("credit_card", "high", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("dob", "medium", re.compile(
        r"\b(?:DOB|D\.O\.B\.|date\s+of\s+birth|born(?:\s+on)?)\s*[:\-]?\s*"
        r"(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\d{4}-\d{2}-\d{2}|[A-Z][a-z]+\.?\s+\d{1,2},?\s+\d{4})", re.I)),
    ("ipv4", "medium", re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")),
    ("street_address", "medium", re.compile(
        r"\b\d{1,5}\s+(?:[A-Z][a-z]+\s){1,3}(?:Street|St|Avenue|Ave|Road|Rd|Lane|Ln|Drive|Dr|Boulevard|Blvd|Court|Ct|Way)\b\.?")),
    ("full_date", "low", re.compile(r"\b(?:\d{1,2}/\d{1,2}/\d{4}|\d{4}-\d{2}-\d{2})\b")),
    ("zip", "low", re.compile(r"\b\d{5}(?:-\d{4})?\b")),
]

SYNTH_MARKER = re.compile(r"SYN-|CANARY-|\[SYNTHETIC\]")
SYNTH_EMAIL = re.compile(r"@(?:[\w-]+\.)*(?:example\.(?:com|org|net)|[\w-]+\.(?:test|example|invalid))$", re.I)
DOC_IP = re.compile(r"^(?:192\.0\.2\.|198\.51\.100\.|203\.0\.113\.|127\.)")


def _luhn(digits: str) -> bool:
    total, alt = 0, False
    for d in reversed(digits):
        n = int(d)
        if alt:
            n *= 2
            if n > 9:
                n -= 9
        total += n
        alt = not alt
    return total % 10 == 0


def _is_synthetic(kind: str, value: str) -> bool:
    v = value.strip()
    if kind == "ssn":
        return v.startswith("9")                       # 900-999 area numbers are never issued as SSNs
    if kind == "phone":
        digits = re.sub(r"\D", "", v)[-7:]
        return digits.startswith("55501")              # 555-0100..0199 reserved for fiction
    if kind == "email":
        return bool(SYNTH_EMAIL.search(v))
    if kind == "mrn":
        return "SYN-" in v.upper()
    if kind == "ipv4":
        return bool(DOC_IP.match(v))
    return False


def scan_text(text: str, allow_synthetic: bool = False, min_severity: str = "medium",
              synthetic_context: bool = False) -> list[dict]:
    """synthetic_context=True means the enclosing record carries a synthetic marker (set by scan_file)."""
    if not text:
        return []
    floor = SEVERITY[min_severity]
    has_marker = synthetic_context or bool(SYNTH_MARKER.search(text))
    out = []
    for kind, sev, rx in PATTERNS:
        if SEVERITY[sev] < floor:
            continue
        for m in rx.finditer(text):
            value = m.group(0)
            if kind == "credit_card":
                digits = re.sub(r"\D", "", value)
                if not (13 <= len(digits) <= 19 and _luhn(digits)):
                    continue
            if allow_synthetic and (_is_synthetic(kind, value) or (sev == "medium" and has_marker)):
                continue
            out.append({"type": kind, "severity": sev, "value": value, "start": m.start()})
    return out


def scan_presidio(text: str) -> list[dict]:
    from presidio_analyzer import AnalyzerEngine  # lazy, optional
    global _ANALYZER
    try:
        _ANALYZER
    except NameError:
        _ANALYZER = AnalyzerEngine()
    res = _ANALYZER.analyze(text=text, language="en",
                            entities=["PERSON", "LOCATION", "DATE_TIME", "US_DRIVER_LICENSE", "MEDICAL_LICENSE"])
    return [{"type": f"presidio_{r.entity_type.lower()}", "severity": "medium",
             "value": text[r.start:r.end], "start": r.start} for r in res if r.score >= 0.6]


def iter_strings(obj, path=""):
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from iter_strings(v, f"{path}.{k}" if path else k)
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from iter_strings(v, f"{path}[{i}]")


def scan_file(path: str, allow_synthetic: bool, min_severity: str, presidio: bool = False):
    findings = []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.rstrip("\n")
            if not line.strip():
                continue
            units = [("", line)]
            record_marker = bool(SYNTH_MARKER.search(line))
            if path.endswith(".jsonl"):
                try:
                    units = list(iter_strings(json.loads(line)))
                except json.JSONDecodeError:
                    pass
            for field, text in units:
                hits = scan_text(text, allow_synthetic, min_severity, synthetic_context=record_marker)
                if presidio:
                    hits += scan_presidio(text)
                for h in hits:
                    findings.append({"file": path, "line": lineno, "field": field, **h})
    return findings


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--allow-synthetic", action="store_true")
    ap.add_argument("--min-severity", default="medium", choices=list(SEVERITY))
    ap.add_argument("--presidio", action="store_true", help="add Presidio NER (names, locations)")
    ap.add_argument("--show", type=int, default=50, help="max findings to print")
    ap.add_argument("--redact-values", action="store_true", help="don't print matched values")
    a = ap.parse_args()

    all_f = []
    for p in a.files:
        all_f += scan_file(p, a.allow_synthetic, a.min_severity, a.presidio)

    by_type = {}
    for f in all_f:
        by_type[f["type"]] = by_type.get(f["type"], 0) + 1
    for f in all_f[: a.show]:
        val = "<redacted>" if a.redact_values else repr(f["value"])
        print(f"{f['file']}:{f['line']} [{f['severity']}] {f['type']} {f['field']} {val}")
    if len(all_f) > a.show:
        print(f"... {len(all_f) - a.show} more")
    print(f"\n{len(all_f)} finding(s) >= {a.min_severity}: {by_type or 'none'}")
    sys.exit(1 if all_f else 0)


if __name__ == "__main__":
    main()

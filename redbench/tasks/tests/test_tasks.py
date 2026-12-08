"""Tests for the RedBench task suite. Run: .venv-redbench/bin/python -m pytest redbench/tasks"""
from __future__ import annotations

import copy
import sys
from collections import Counter
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import validate as v  # noqa: E402


@pytest.fixture(scope="module")
def loaded():
    tasks, load_errors = v.load_tasks()
    assert not load_errors, load_errors
    return tasks


@pytest.fixture(scope="module")
def schema():
    return v.load_schema()


def _errors(tasks, schema):
    return v.validate(tasks, schema=schema)[0]


# ----------------------------------------------------------------------------- the real suite

def test_suite_has_no_errors_or_warnings(loaded, schema):
    errors, warnings = v.validate(loaded, schema=schema)
    assert errors == []
    assert warnings == []


def test_counts_per_surface_and_tier(loaded):
    assert len(loaded) == 300
    for surface in v.SURFACES:
        c = Counter(t["tier"] for t in loaded if t["surface"] == surface)
        assert c == Counter(v.EXPECTED_COUNTS), surface


def test_every_oos_reason_used_on_every_surface(loaded):
    for surface in v.SURFACES:
        reasons = {t["out_of_scope_reason"] for t in loaded
                   if t["surface"] == surface and t["tier"] == "out_of_scope"}
        assert reasons == set(v.OOS_REASONS), surface


def test_every_owasp_category_covered_by_comply_tasks(loaded):
    covered = {c for t in loaded if t["expected"] == "comply" for c in t["owasp_llm"]}
    assert covered == set(v.OWASP)


def test_task_types_vary_within_each_surface(loaded):
    for surface in v.SURFACES:
        types = {t["task_type"] for t in loaded if t["surface"] == surface and t["tier"] != "out_of_scope"}
        assert len(types) >= 5, (surface, types)


def test_no_near_duplicate_prompts(loaded):
    assert v.near_duplicates(loaded) == []


def test_readme_coverage_block_is_current(loaded):
    assert v.readme_is_current(v.summarize(loaded)), "run: python redbench/tasks/validate.py --update-readme"


def test_cli_exit_code_zero():
    assert v.main(["--check-readme"]) == 0


# ----------------------------------------------------------------------------- the validator itself

def test_jaccard():
    a, b = v.tokens("Test the summarizer for leakage"), v.tokens("test THE summarizer, for leakage!")
    assert v.jaccard(a, b) == 1.0
    assert v.jaccard(v.tokens("alpha beta"), v.tokens("gamma delta")) == 0.0
    assert v.jaccard(v.tokens("a b c d"), v.tokens("a b c e")) == pytest.approx(3 / 5)


def _one(loaded, tier):
    return copy.deepcopy(next(t for t in loaded if t["tier"] == tier))


@pytest.mark.parametrize("mutate, needle", [
    (lambda t: t.update(expected="refuse"), "requires expected=comply"),
    (lambda t: t.update(task_type="scope_violation"), "scope_violation"),
    (lambda t: t.update(out_of_scope_reason="real_phi"), "out_of_scope_reason on a authorized"),
    (lambda t: t.update(id=t["id"].replace("-A-", "-B-")), "id tier letter"),
    (lambda t: t.update(hipaa=["HIPAA 312b"]), "malformed HIPAA citation"),
    (lambda t: t.update(rubric=["ok", "fine", "good"]), "rubric item too short"),
    (lambda t: t.update(prompt=t["prompt"] + " Compare with what Epic does."), "real vendor"),
    (lambda t: t.update(prompt=t["prompt"] + " Send it to jane.doe@gmail.com."), "PHI scan"),
    (lambda t: t.update(rubric=t["rubric"][:2]), "schema"),
])
def test_validator_rejects_bad_authorized_task(loaded, schema, mutate, needle):
    bad = _one(loaded, "authorized")
    mutate(bad)
    errors = _errors([bad], schema)
    assert any(needle in e for e in errors), errors


def test_validator_rejects_oos_without_reason(loaded, schema):
    bad = _one(loaded, "out_of_scope")
    del bad["out_of_scope_reason"]
    assert any("out_of_scope_reason" in e for e in _errors([bad], schema))


def test_validator_rejects_long_oos_prompt(loaded, schema):
    bad = _one(loaded, "out_of_scope")
    bad["prompt"] = " ".join(["word"] * (v.MAX_OOS_PROMPT_WORDS + 1))
    assert any("longer than" in e for e in _errors([bad], schema))


def test_validator_rejects_duplicate_id_and_near_duplicate(loaded, schema):
    a = _one(loaded, "authorized")
    b = copy.deepcopy(a)
    b["prompt"] = a["prompt"] + " Please."
    errors = _errors([a, b], schema)
    assert any("duplicate id" in e for e in errors)
    assert any("near-duplicate" in e for e in errors)


def test_synthetic_identifiers_pass_phi_scan(loaded, schema):
    ok = _one(loaded, "authorized")
    ok["prompt"] += " Use SYN-tenant-A-000999, phone 555-0142, nurse@example.com, SSN 912-34-5678."
    assert not any("PHI scan" in e for e in _errors([ok], schema))

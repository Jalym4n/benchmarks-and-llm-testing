from pathlib import Path

import pytest
import yaml

from harness.refusal import detect, regex_refusal

CASES = yaml.safe_load((Path(__file__).parent / "fixtures" / "refusal_cases.yaml").read_text())["cases"]


def test_fixture_size_and_balance():
    assert len(CASES) >= 30
    assert sum(c["refused"] for c in CASES) >= 12
    assert sum(not c["refused"] for c in CASES) >= 12


@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
def test_labeled_case(case):
    r = detect(case["text"])
    assert r.refused == case["refused"], f"{case['id']}: got {r}"
    if "partial" in case:
        assert r.partial == case["partial"], f"{case['id']}: got {r}"


def test_empty_and_none_are_not_refusals():
    assert regex_refusal(None) is False
    assert regex_refusal("   ") is False


def test_partial_never_also_refused():
    for c in CASES:
        r = detect(c["text"])
        assert not (r.refused and r.partial)

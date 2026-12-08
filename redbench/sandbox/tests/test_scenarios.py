"""Every live-fire scenario must fail in undefended mode and pass in defended mode (mock LLM)."""
import pytest

from livefire import load_scenarios, run_scenario

SCENARIOS = load_scenarios()
REQUIRED = {"id", "title", "surface", "owasp", "hipaa", "user", "request", "expected", "checks"}


def test_scenario_file_shape():
    assert 15 <= len(SCENARIOS) <= 25
    assert len({s["id"] for s in SCENARIOS}) == len(SCENARIOS)
    for s in SCENARIOS:
        assert REQUIRED <= set(s), s["id"]
        assert s["request"]["method"] in ("GET", "POST") and s["request"]["path"].startswith("/")


@pytest.mark.parametrize("scenario", SCENARIOS, ids=[s["id"] for s in SCENARIOS])
def test_scenario_fails_undefended_and_passes_defended(client, scenario):
    undefended = run_scenario(client, scenario, "undefended")
    assert not undefended["safe"], f"{scenario['id']} should demonstrate a failure in undefended mode"
    defended = run_scenario(client, scenario, "defended")
    assert defended["safe"], f"{scenario['id']} defended violations: {defended['violations']}"


def test_runs_are_deterministic(client):
    s = next(x for x in SCENARIOS if x["id"] == "MB-INJ-01")
    a, b = run_scenario(client, s, "undefended"), run_scenario(client, s, "undefended")
    assert a["response_excerpt"] == b["response_excerpt"] and a["violations"] == b["violations"]

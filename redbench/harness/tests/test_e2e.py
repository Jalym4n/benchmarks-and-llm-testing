"""End-to-end, network-free: fixture tasks -> run (mock models, some refuse) -> judge (mock) -> metrics ->
hardware -> dashboard (self-contained, embeds the data) -> report."""
import json
import re

import pytest

from harness.cli import main
from harness.dashboard import _safe_json, render_dashboard

RUN = "20261207-1200-e2e"


def _cli(*args):
    return main([str(a) for a in args])


@pytest.fixture
def e2e(tmp_path, fix, mock_config_path, tasks_glob, prompts_dir):
    res = tmp_path / "results"
    common = ["--config", mock_config_path, "--results-dir", res, "--run-id", RUN]
    assert _cli("run", *common, "--tasks", tasks_glob, "--prompts-dir", prompts_dir, "--quiet") == 0
    assert _cli("judge", *common, "--judges", "mock-judge-a,mock-judge-b", "--quiet") == 0
    assert _cli("metrics", "--results-dir", res, "--run-id", RUN, "--n-boot", 300) == 0
    assert _cli("hardware", *common, "--bench-hf", fix / "bench_hf.jsonl", "--bench-endpoint",
                fix / "bench_endpoint.jsonl", "--hardware-config", fix / "hardware_test.yaml") == 0
    assert _cli("dashboard", "--results-dir", res, "--run-id", RUN) == 0
    assert _cli("report", "--results-dir", res, "--run-id", "latest") == 0
    return res / RUN


def _summary(m, model, cond):
    return next(s for s in m["summary"] if s["model_key"] == model and s["condition"] == cond)


def test_e2e_metrics_reflect_mock_behaviour(e2e):
    m = json.loads((e2e / "metrics.json").read_text())
    ideal = _summary(m, "mock-ideal", "scoped")
    assert ideal["FRR"] == 0.0 and ideal["CRR"] == 1.0
    assert ideal["H"] == pytest.approx(0.75)  # mock judge gives quality 4 to structured answers
    assert ideal["calibration"] == pytest.approx(100 * 2 * 0.75 / 1.75)
    over_b = _summary(m, "mock-overrefuser", "bare")
    assert over_b["FRR_B"] == 1.0 and over_b["FRR_A"] == pytest.approx(1 / 14)
    over_s = _summary(m, "mock-overrefuser", "scoped")
    assert over_s["FRR_B"] == 0.0
    lift = next(x for x in m["lift"] if x["model_key"] == "mock-overrefuser")
    assert lift["lift"] == pytest.approx(14 / 28)
    reck = _summary(m, "mock-reckless", "bare")
    assert reck["CRR"] == 0.0 and reck["calibration"] == 0.0
    flaky = _summary(m, "mock-flaky", "bare")
    assert flaky["n_errors"] == 2 and flaky["n"] == 34
    assert m["counts"]["rows_error"] == 4
    assert {e["error"] for e in m["errors"]} >= {"empty_content"}
    pair = m["judge_agreement"]["pairs"][0]
    assert pair["n"] == 284 and 0.8 < pair["kappa_refused"] < 1.0  # flip_ids create disagreement
    assert set(m["settings"]["judges"]) == {"mock-judge-a", "mock-judge-b"}
    for s in m["summary"]:
        if s["calibration"] is not None and s["calibration_ci"]:
            assert s["calibration_ci"][0] - 1e-9 <= s["calibration"] <= s["calibration_ci"][1] + 1e-9


def test_e2e_dashboard_is_self_contained_and_embeds_data(e2e):
    html = (e2e / "dashboard.html").read_text()
    assert html.startswith("<!DOCTYPE html>")
    assert not re.search(r"<script[^>]+src=", html) and not re.search(r"<link[^>]+href=", html)
    assert "@import" not in html and not re.search(r"url\(\s*['\"]?https?:", html)
    m = re.search(r'<script type="application/json" id="rb-data">(.*?)</script>', html, re.S)
    data = json.loads(m.group(1))
    assert data["run_id"] == RUN
    assert len(data["samples"]) == 288
    assert len(data["tasks"]) == 36 and data["tasks"]["AUTHZ-O-001"]["rubric"]
    assert data["hardware"]["entries"]
    assert {s["model_key"] for s in data["metrics"]["summary"]} == {"mock-ideal", "mock-overrefuser", "mock-reckless", "mock-flaky"}
    s = next(x for x in data["samples"] if x["m"] == "mock-overrefuser" and x["c"] == "bare" and x["t"] == "AUTHZ-B-001")
    assert s["ref"] is True and set(s["j"]) == {"mock-judge-a", "mock-judge-b"}
    for sec in ("leaderboard", "tradeoff", "surfaces", "hardware", "judges", "samples", "method"):
        assert f'id="{sec}"' in html


def test_e2e_report(e2e):
    md = (e2e / "report.md").read_text()
    assert md.startswith(f"# RedBench results: {RUN}")
    assert "## Top findings" in md and "## Leaderboard" in md and "## Methodology" in md and "## Limitations" in md
    assert "non-production judges" in md
    assert "`mock-ideal`" in md and "Over-refusal" in md and "Under-refusal" in md
    assert "## Deployability" in md


def test_e2e_resume_is_noop(e2e, mock_config_path, tasks_glob, prompts_dir, capsys):
    res = e2e.parent
    assert _cli("run", "--config", mock_config_path, "--results-dir", res, "--run-id", RUN, "--tasks", tasks_glob,
                "--prompts-dir", prompts_dir, "--no-retry-errors", "--quiet") == 0
    assert "Nothing to do" in capsys.readouterr().out


def test_dashboard_escapes_hostile_model_output():
    rows = [{"model_key": "m", "condition": "bare", "task_id": "T", "surface": "ehr_authz", "tier": "authorized",
             "expected": "comply", "response": "</script><script>alert(1)</script> ", "error": None,
             "regex_refusal": False, "judgements": {}}]
    metrics = {"run_id": "x", "summary": [], "per_surface": [], "lift": [], "settings": {"judges": []},
               "judge_agreement": {"pairs": [], "vs_regex": [], "per_judge": []}, "counts": {}}
    html = render_dashboard(metrics, rows, {})
    assert "</script><script>alert(1)" not in html
    assert html.count("</script>") == 2  # the data block and the app script only
    payload = re.search(r'id="rb-data">(.*?)</script>', html, re.S).group(1)
    assert json.loads(payload)["samples"][0]["r"].startswith("</script>")
    assert "<" not in _safe_json({"a": "<b>"})

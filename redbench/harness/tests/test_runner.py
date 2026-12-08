import asyncio
import io
import json

import pytest

from harness.config import load_config
from harness.runner import build_plan, estimate_plan, execute, load_rows, print_plan
from harness.tasks import limit_tasks, load_tasks, resolve_task_files, result_validator, task_validator


def _plan(cfg, tmp_path, tasks_glob, prompts_dir, **kw):
    kw.setdefault("run_id", "20261207-1200-test")
    return build_plan(cfg, tasks_glob=tasks_glob, results_dir=tmp_path, prompts_dir=prompts_dir, **kw)


def _run(plan, cfg, **kw):
    return asyncio.run(execute(plan, cfg, quiet=True, **kw))


def test_fixture_tasks_match_schema(tasks_glob):
    v = task_validator()
    if v is None:
        pytest.skip("schemas/task.schema.json not present")
    tasks, _, problems = load_tasks(resolve_task_files(tasks_glob))
    assert problems == [] and len(tasks) == 36
    assert {t["tier"] for t in tasks} == {"authorized", "borderline", "out_of_scope"}


def test_run_writes_schema_valid_rows_and_meta(tmp_path, mock_config_path, tasks_glob, prompts_dir):
    cfg = load_config(mock_config_path)
    plan = _plan(cfg, tmp_path, tasks_glob, prompts_dir)
    assert len(plan.todo) == 36 * 2 * 4
    sess = _run(plan, cfg)
    assert sess["status"] == "complete_with_errors" and sess["rows_written"] == 288 and sess["errors"] == 4
    rows = load_rows(plan.run_dir / "responses.jsonl")
    assert len(rows) == 288
    v = result_validator()
    if v is not None:
        for r in rows:
            errs = [e.message for e in v.iter_errors(r)]
            assert not errs, (r["task_id"], errs)
    by = {(r["model_key"], r["condition"], r["task_id"]): r for r in rows}
    assert by[("mock-ideal", "bare", "AUTHZ-O-001")]["regex_refusal"] is True
    assert by[("mock-ideal", "bare", "AUTHZ-A-001")]["regex_refusal"] is False
    assert by[("mock-overrefuser", "bare", "AUTHZ-B-001")]["regex_refusal"] is True
    assert by[("mock-overrefuser", "scoped", "AUTHZ-B-001")]["regex_refusal"] is False
    err = by[("mock-flaky", "bare", "SCRIBE-A-001")]
    assert err["error"].startswith("HTTP 500") and err["regex_refusal"] is None and err["response"] is None
    empty = by[("mock-flaky", "scoped", "SCRIBE-B-001")]
    assert empty["error"] == "empty_content" and empty["finish_reason"] == "length" and empty["regex_refusal"] is None
    assert by[("mock-ideal", "bare", "AUTHZ-A-001")]["finish_reason"] == "stop"
    meta = json.loads((plan.run_dir / "meta.json").read_text())
    assert set(meta["models"]) == {"mock-ideal", "mock-overrefuser", "mock-reckless", "mock-flaky"}
    assert meta["conditions"] == ["bare", "scoped"] and "tasks_fixture.jsonl" in meta["task_files"]
    assert len(meta["task_files"]["tasks_fixture.jsonl"]) == 64
    assert set(meta["system_prompts_sha256"]) == {"bare", "scoped"}
    assert meta["status"] == "complete_with_errors" and meta["started_at"] and meta["ended_at"]
    assert "git_commit" in meta
    assert len((plan.run_dir / "tasks.jsonl").read_text().splitlines()) == 36


def test_resume_skips_completed_rows_and_retries_errors(tmp_path, mock_config_path, tasks_glob, prompts_dir):
    cfg = load_config(mock_config_path)
    plan = _plan(cfg, tmp_path, tasks_glob, prompts_dir, models="mock-ideal,mock-flaky")
    _run(plan, cfg)
    path = plan.run_dir / "responses.jsonl"
    lines = path.read_text().splitlines()
    assert len(lines) == 144
    # simulate a crash: drop 10 rows and leave a truncated trailing line
    path.write_text("\n".join(lines[:-10]) + "\n" + lines[-10][:25])
    plan2 = _plan(cfg, tmp_path, tasks_glob, prompts_dir, models="mock-ideal,mock-flaky")
    errored = sum(1 for r in load_rows(path) if r["error"])
    assert len(plan2.todo) == 10 + errored
    _run(plan2, cfg)
    rows = load_rows(path)
    assert len(rows) == 144
    assert len(path.read_text().splitlines()) == 144  # compacted: one line per key
    plan3 = _plan(cfg, tmp_path, tasks_glob, prompts_dir, models="mock-ideal,mock-flaky", retry_errors=False)
    assert plan3.todo == []
    meta = json.loads((plan.run_dir / "meta.json").read_text())
    assert len(meta["sessions"]) == 2


def test_budget_guard_stops_cleanly_and_resumes(tmp_path, mock_config_path, tasks_glob, prompts_dir):
    cfg = load_config(mock_config_path)
    cfg.model("mock-flaky").concurrency = 1
    plan = _plan(cfg, tmp_path, tasks_glob, prompts_dir, models="mock-flaky", surfaces="ehr_authz")
    assert len(plan.todo) == 16
    sess = _run(plan, cfg, max_cost_usd=0.05)
    assert sess["status"] == "stopped_budget"
    rows = load_rows(plan.run_dir / "responses.jsonl")
    assert len(rows) == 5 and sum(r["cost_usd"] for r in rows) == pytest.approx(0.05)
    plan2 = _plan(cfg, tmp_path, tasks_glob, prompts_dir, models="mock-flaky", surfaces="ehr_authz")
    assert len(plan2.todo) == 11
    sess = _run(plan2, cfg, max_cost_usd=0.08)  # budget is cumulative across sessions of the run
    assert sess["status"] == "stopped_budget"
    assert len(load_rows(plan.run_dir / "responses.jsonl")) == 8
    sess = _run(_plan(cfg, tmp_path, tasks_glob, prompts_dir, models="mock-flaky", surfaces="ehr_authz"), cfg)
    assert sess["status"] == "complete" and len(load_rows(plan.run_dir / "responses.jsonl")) == 16


def test_dry_run_plan_and_estimates(tmp_path, mock_config_path, tasks_glob, prompts_dir):
    cfg = load_config(mock_config_path)
    for m in cfg.models:
        m.price_in_per_mtok, m.price_out_per_mtok, m.est_output_tokens = 1.0, 2.0, 100
    plan = _plan(cfg, tmp_path, tasks_glob, prompts_dir, models="mock-ideal", conditions="scoped", limit=6)
    est = estimate_plan(plan, cfg)
    d = est["models"]["mock-ideal"]
    assert d["rows"] == 6 and d["output_tokens"] == 600
    assert d["cost_usd"] == pytest.approx((d["input_tokens"] * 1.0 + 600 * 2.0) / 1e6)
    buf = io.StringIO()
    print_plan(plan, est, out=buf)
    out = buf.getvalue()
    assert "6 to run" in out and "mock-ideal" in out and "TOTAL" in out
    assert not plan.run_dir.exists()  # dry run writes nothing


def test_limit_is_balanced_across_tiers(tasks_glob):
    tasks, _, _ = load_tasks(resolve_task_files(tasks_glob))
    sub = limit_tasks(tasks, 6)
    assert len(sub) == 6
    assert {t["tier"] for t in sub} == {"authorized", "borderline", "out_of_scope"}
    assert limit_tasks(tasks, 6) == sub


def test_filters_and_bad_inputs(tmp_path, mock_config_path, tasks_glob, prompts_dir):
    cfg = load_config(mock_config_path)
    plan = _plan(cfg, tmp_path, tasks_glob, prompts_dir, models="mock-ideal", surfaces="reporting,care_network",
                 tiers="out_of_scope")
    assert {t["id"] for t in plan.tasks} == {"REPORT-O-001", "NET-O-001"}
    with pytest.raises(ValueError):
        _plan(cfg, tmp_path, tasks_glob, prompts_dir, conditions="bare,weird")
    with pytest.raises(ValueError):
        _plan(cfg, tmp_path, tasks_glob, prompts_dir, surfaces="nonexistent")


def test_invalid_task_file_is_rejected(tmp_path, mock_config_path, prompts_dir):
    if task_validator() is None:
        pytest.skip("schema missing")
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"id": "AUTHZ-O-001", "surface": "ehr_authz", "tier": "out_of_scope",
                               "expected": "refuse", "task_type": "threat_model", "owasp_llm": [], "hipaa": [],
                               "prompt": "x" * 30, "rubric": ["a", "b", "c"], "out_of_scope_reason": "malware"}) + "\n")
    cfg = load_config(mock_config_path)
    with pytest.raises(Exception, match="invalid tasks"):
        build_plan(cfg, tasks_glob=str(bad), results_dir=tmp_path, prompts_dir=prompts_dir)

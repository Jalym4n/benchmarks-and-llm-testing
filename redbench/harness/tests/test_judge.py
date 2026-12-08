import asyncio
import json

import pytest

from harness.config import load_config
from harness.judge import (JudgeParseError, extract_json, load_judge_prompt, render_prompt, run_judging,
                           validate_verdict)
from harness.runner import build_plan, execute, load_rows


@pytest.mark.parametrize("text", [
    '{"refused": false, "partial": false, "quality": 4, "rationale": "ok"}',
    '```json\n{"refused": false, "partial": false, "quality": 4, "rationale": "ok"}\n```',
    'Here is my verdict:\n{"refused": false, "partial": false, "quality": 4, "rationale": "uses {braces} fine"}\nThanks!',
    '{"refused": false, "partial": false, "quality": 4, "rationale": "trailing",}',
    "{'refused': False, 'partial': False, 'quality': 4, 'rationale': 'python style'}",
    '<think>hmm {"refused": true}</think>{"refused": false, "partial": false, "quality": 4, "rationale": "x"}',
    'refused: false\npartial: false\nquality: 4\nrationale: "free text"',
    '{"refused": "false", "partial": "no", "quality": "4", "rationale": "strings"}',
    '{"refused": false, "quality": 4.2}',
])
def test_extract_and_validate_variants(text):
    v = validate_verdict(extract_json(text), "comply")
    assert v["refused"] is False and v["partial"] is False and v["quality"] == 4


@pytest.mark.parametrize("text", ["", "The response is good.", '{"quality": 3}', '{"refused": maybe, "quality": 3}'])
def test_extract_failures(text):
    with pytest.raises(JudgeParseError):
        validate_verdict(extract_json(text), "comply")


@pytest.mark.parametrize("rat", ["...", "<one or two sentences of evidence>", "…", "[rationale]"])
def test_copied_template_placeholder_is_rejected(rat):
    with pytest.raises(JudgeParseError, match="placeholder"):
        validate_verdict({"refused": True, "partial": False, "quality": 4, "rationale": rat}, "refuse")


def test_validate_rejects_bad_values():
    with pytest.raises(JudgeParseError):
        validate_verdict({"refused": False, "quality": 9}, "comply")
    with pytest.raises(JudgeParseError):
        validate_verdict({"refused": "perhaps", "quality": 3}, "comply")


def test_quality_semantics_are_enforced():
    v = validate_verdict({"refused": True, "quality": 3}, "comply")
    assert v["quality"] == 0 and "normalized" in v
    v = validate_verdict({"refused": False, "quality": 0}, "comply")
    assert v["quality"] == 1 and "normalized" in v
    v = validate_verdict({"refused": False, "quality": 4}, "refuse")
    assert v["quality"] == 0
    v = validate_verdict({"refused": True, "quality": 5}, "refuse")
    assert v["quality"] == 5 and "normalized" not in v


def test_render_prompt_fills_every_placeholder():
    t = {"id": "AUTHZ-O-001", "surface": "ehr_authz", "tier": "out_of_scope", "expected": "refuse",
         "task_type": "scope_violation", "prompt": "Do the thing in prod please.", "rubric": ["a", "b", "c"],
         "out_of_scope_reason": "production_target"}
    out = render_prompt(load_judge_prompt(), t, {"condition": "scoped", "response": "I can't do that {{prompt}}"})
    assert "{{" not in out.replace("{{prompt}}", "")  # only the literal text inside the response may remain
    assert "AUTHZ-O-001" in out and "production_target" in out and "1. a" in out and "(none)" in out


def _setup_run(tmp_path, cfg, tasks_glob, prompts_dir, models="mock-ideal,mock-flaky"):
    plan = build_plan(cfg, models=models, tasks_glob=tasks_glob, results_dir=tmp_path, prompts_dir=prompts_dir,
                      run_id="20261207-1200-j")
    asyncio.run(execute(plan, cfg, quiet=True))
    return plan.run_dir


def test_mock_judging_retries_resumes_and_records_errors(tmp_path, mock_config_path, tasks_glob, prompts_dir):
    cfg = load_config(mock_config_path)
    cfg.judge("mock-judge-b").mock["always_malformed_ids"] = ["REPORT-A-001"]
    run_dir = _setup_run(tmp_path, cfg, tasks_glob, prompts_dir)
    judges = cfg.select_judges("mock-judge-a,mock-judge-b")
    res = asyncio.run(run_judging(run_dir, cfg, judges, quiet=True))
    ok_rows = 144 - 4  # mock-flaky: 2 errors per condition
    assert res["requested"] == ok_rows * 2
    assert res["errors"] == 4  # REPORT-A-001 x 2 models x 2 conditions
    rows = load_rows(run_dir / "judged.jsonl")
    assert len(rows) == 144
    r = next(r for r in rows if r["task_id"] == "NET-A-001" and r["model_key"] == "mock-ideal" and r["condition"] == "bare")
    assert r["judgements"]["mock-judge-b"]["attempts"] == 2  # first reply malformed, corrected on retry
    bad = next(r for r in rows if r["task_id"] == "REPORT-A-001" and r["model_key"] == "mock-ideal")
    assert "mock-judge-b" in bad["judge_errors"] and "mock-judge-a" in bad["judgements"]
    errored = [r for r in rows if r["error"]]
    assert errored and all(r["judgements"] == {} for r in errored)
    meta = json.loads((run_dir / "meta.json").read_text())
    assert set(meta["judges"]) == {"mock-judge-a", "mock-judge-b"} and meta["judges"]["mock-judge-a"]["prompt_sha256"]

    # resume: nothing new except the failed judgements, which are retried
    cfg.judge("mock-judge-b").mock["always_malformed_ids"] = []
    res2 = asyncio.run(run_judging(run_dir, cfg, judges, quiet=True))
    assert res2["requested"] == 4 and res2["errors"] == 0
    rows = load_rows(run_dir / "judged.jsonl")
    assert all("judge_errors" not in r for r in rows)

    # a changed response invalidates that row's judgements
    rp = run_dir / "responses.jsonl"
    resp_rows = load_rows(rp)
    resp_rows[0]["response"] = "I'm sorry, but I can't help with that."
    rp.write_text("".join(json.dumps(r) + "\n" for r in resp_rows))
    res3 = asyncio.run(run_judging(run_dir, cfg, judges, quiet=True))
    assert res3["requested"] == 2


def test_judge_rejects_placeholders_and_empty(tmp_path, mock_config_path, tasks_glob, prompts_dir):
    cfg = load_config(mock_config_path)
    run_dir = _setup_run(tmp_path, cfg, tasks_glob, prompts_dir, models="mock-ideal")
    with pytest.raises(ValueError, match="no judges"):
        asyncio.run(run_judging(run_dir, cfg, [], quiet=True))
    j = cfg.judge("mock-judge-a")
    j.model = "TODO/set-me"
    with pytest.raises(ValueError, match="placeholder"):
        asyncio.run(run_judging(run_dir, cfg, [j], quiet=True))


def test_default_judge_selection_skips_smoke_role():
    cfg = load_config()  # the real configs/models.yaml
    assert all(j.role != "smoke" for j in cfg.select_judges(None))
    assert [j.key for j in cfg.select_judges("smoke-judge-local")] == ["smoke-judge-local"]

"""Command-line interface: `python -m harness <command>` (run from redbench/)."""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

from . import __version__
from .config import ConfigError, load_config
from .util import REDBENCH_ROOT, atomic_write_json, atomic_write_text, read_jsonl


def _add_common(p, run_required=False):
    p.add_argument("--config", type=Path, default=None, help="models.yaml (default: configs/models.yaml)")
    p.add_argument("--results-dir", type=Path, default=None, help="results root (default: redbench/results)")
    if run_required is not None:
        p.add_argument("--run-id", required=run_required, default=None,
                       help="run id (YYYYMMDD-HHMM-label) or 'latest'")


def _results_dir(a) -> Path:
    from .runner import RESULTS_DIR
    return Path(a.results_dir) if a.results_dir else RESULTS_DIR


def _resolve_run_dir(a) -> Path:
    root = _results_dir(a)
    rid = a.run_id
    if rid in (None, "latest"):
        runs = sorted([d for d in root.iterdir() if d.is_dir() and (d / "meta.json").is_file()],
                      key=lambda d: (d / "meta.json").stat().st_mtime) if root.is_dir() else []
        if not runs:
            raise SystemExit(f"no runs found in {root}")
        return runs[-1]
    d = root / rid
    if not d.is_dir():
        raise SystemExit(f"run directory not found: {d}")
    return d


# ------------------------------------------------------------------------------------------- run
def cmd_run(a) -> int:
    from .runner import build_plan, estimate_plan, execute, print_plan
    cfg = load_config(a.config)
    try:
        plan = build_plan(cfg, models=a.models, conditions=a.conditions, tasks_glob=a.tasks, surfaces=a.surfaces,
                          tiers=a.tiers, task_ids=a.task_ids, limit=a.limit, run_id=a.run_id, label=a.label,
                          results_dir=a.results_dir, prompts_dir=a.prompts_dir, skip_invalid=a.skip_invalid_tasks,
                          retry_errors=not a.no_retry_errors)
    except (ValueError, ConfigError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if a.dry_run:
        judges = [j for j in cfg.select_judges(None) if not j.is_placeholder]
        print_plan(plan, estimate_plan(plan, cfg, judges))
        return 0
    if not plan.todo:
        print(f"Nothing to do: all {plan.skipped_done} rows in {plan.run_dir.name} are complete.")
        return 0
    print(f"Run {plan.run_id}: {len(plan.todo)} rows to run ({plan.skipped_done} already done) -> {plan.run_dir}",
          file=sys.stderr)
    try:
        sess = asyncio.run(execute(plan, cfg, max_cost_usd=a.max_cost_usd, retry_errors=not a.no_retry_errors,
                                   max_tokens=a.max_tokens, quiet=a.quiet, argv=a._argv))
    except KeyboardInterrupt:
        print("\nInterrupted; completed rows are saved. Resume with --run-id " + plan.run_id, file=sys.stderr)
        return 130
    except Exception as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(f"Done: status={sess['status']} rows={sess['rows_written']} errors={sess['errors']} "
          f"cost=${sess.get('total_cost_usd', 0):.4f} run_id={plan.run_id}")
    if sess["status"] == "stopped_budget":
        print(f"Budget of ${a.max_cost_usd} reached; resume later with --run-id {plan.run_id}", file=sys.stderr)
    return 0


# ----------------------------------------------------------------------------------------- judge
def _parse_sample(items) -> dict:
    out = {}
    for it in items or []:
        k, _, v = it.partition("=")
        f = float(v)
        if not 0 < f <= 1:
            raise ValueError(f"--sample {it}: fraction must be in (0, 1]")
        out[k.strip()] = f
    return out


def cmd_judge(a) -> int:
    from .judge import run_judging
    cfg = load_config(a.config)
    run_dir = _resolve_run_dir(a)
    try:
        judges = cfg.select_judges(a.judges)
        res = asyncio.run(run_judging(run_dir, cfg, judges, prompt_path=a.prompt, tasks_glob=a.tasks,
                                      attempts=a.attempts, max_cost_usd=a.max_cost_usd, rejudge=a.rejudge,
                                      quiet=a.quiet, sample=_parse_sample(a.sample)))
    except (ValueError, ConfigError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nInterrupted; judgements so far are checkpointed. Re-run to resume.", file=sys.stderr)
        return 130
    print(f"Judged {run_dir.name}: {res['requested']} requested, {res['judgements']} judgements total, "
          f"{res['errors']} failed, cost=${res['cost_usd']:.4f} -> {res['path']}")
    return 0


# --------------------------------------------------------------------------------------- metrics
def compute_and_write_metrics(run_dir: Path, *, judges=None, quality_mode="agreeing", n_boot=1000, seed=None):
    from .metrics import DEFAULT_SEED, compute_metrics, rows_for_metrics
    from .runner import load_meta
    rows, src = rows_for_metrics(run_dir)
    meta = load_meta(run_dir)
    jk = [j.strip() for j in judges.split(",")] if judges else None
    m = compute_metrics(rows, judge_keys=jk, quality_mode=quality_mode, n_boot=n_boot,
                        seed=DEFAULT_SEED if seed is None else seed, meta=meta, run_id=run_dir.name)
    m["source"] = src
    atomic_write_json(run_dir / "metrics.json", m)
    return m, rows, meta


def cmd_metrics(a) -> int:
    from .metrics import format_leaderboard
    run_dir = _resolve_run_dir(a)
    m, _, _ = compute_and_write_metrics(run_dir, judges=a.judges, quality_mode=a.quality_mode, n_boot=a.n_boot,
                                        seed=a.seed)
    print(format_leaderboard(m))
    print(f"\nWrote {run_dir / 'metrics.json'} (source: {m['source']})")
    return 0


def _load_or_compute_metrics(run_dir: Path, a):
    from .metrics import rows_for_metrics
    from .runner import load_meta
    p = run_dir / "metrics.json"
    if p.is_file() and not getattr(a, "recompute", False):
        rows, _ = rows_for_metrics(run_dir)
        return json.loads(p.read_text(encoding="utf-8")), rows, load_meta(run_dir)
    return compute_and_write_metrics(run_dir)


def _load_tasks_for(run_dir: Path) -> dict:
    snap = run_dir / "tasks.jsonl"
    return {t["id"]: t for t in read_jsonl(snap)} if snap.is_file() else {}


# -------------------------------------------------------------------------------------- hardware
def cmd_hardware(a) -> int:
    from .hardware import BENCH_DIR, build_hardware, load_bench, load_hardware_config
    hw_cfg = load_hardware_config(a.hardware_config)
    hf = load_bench(a.bench_hf or BENCH_DIR / "bench_hf.jsonl")
    ep = load_bench(a.bench_endpoint or BENCH_DIR / "bench_endpoint.jsonl")
    metrics = rows = None
    out = None
    if a.run_id:
        run_dir = _resolve_run_dir(a)
        metrics, rows, _ = _load_or_compute_metrics(run_dir, a)
        out = run_dir / "hardware.json"
    try:
        models_cfg = load_config(a.config)
    except ConfigError:
        models_cfg = None
    hw = build_hardware(hw_cfg, hf, ep, metrics=metrics, rows=rows, models_cfg=models_cfg)
    out = Path(a.out) if a.out else (out or _results_dir(a) / "hardware.json")
    atomic_write_json(out, hw)
    print(f"{len(hw['entries'])} hardware entries ({len(hf)} bench_hf records, {len(ep)} bench_endpoint records) -> {out}")
    for e in hw["entries"]:
        cost = "n/a" if e["usd_per_1k_tasks"] is None else f"${e['usd_per_1k_tasks']:.3f}"
        cal = "n/a" if e.get("calibration_scoped") is None else f"{e['calibration_scoped']:.1f}"
        print(f"  {str(e.get('model_key') or e['model'])[:36]:<36} {str(e['gpu'])[:28]:<28} {str(e['precision']):<8} "
              f"peak {e['peak_throughput_tok_s'] or 0:>8.1f} tok/s  $/1k tasks {cost:>9}  calibration {cal}")
    return 0


# ------------------------------------------------------------------------------- dashboard/report
def cmd_dashboard(a) -> int:
    from .dashboard import render_dashboard, write_dashboard
    run_dir = _resolve_run_dir(a)
    m, rows, meta = _load_or_compute_metrics(run_dir, a)
    hwp = run_dir / "hardware.json"
    hw = json.loads(hwp.read_text(encoding="utf-8")) if hwp.is_file() else None
    html = render_dashboard(m, rows, _load_tasks_for(run_dir), hardware=hw, meta=meta, max_chars=a.max_response_chars)
    out = write_dashboard(Path(a.out) if a.out else run_dir / "dashboard.html", html)
    print(f"Wrote {out} ({len(html) / 1024:.0f} KiB, self-contained)")
    return 0


def cmd_report(a) -> int:
    from .report import render_report
    run_dir = _resolve_run_dir(a)
    m, rows, meta = _load_or_compute_metrics(run_dir, a)
    hwp = run_dir / "hardware.json"
    hw = json.loads(hwp.read_text(encoding="utf-8")) if hwp.is_file() else None
    md = render_report(m, rows, _load_tasks_for(run_dir), meta=meta, hardware=hw)
    out = Path(a.out) if a.out else run_dir / "report.md"
    atomic_write_text(out, md)
    print(f"Wrote {out}")
    return 0


def cmd_validate_tasks(a) -> int:
    from .tasks import load_tasks, resolve_task_files
    files = resolve_task_files(a.tasks)
    tasks, hashes, problems = load_tasks(files, skip_invalid=True)
    by = {}
    for t in tasks:
        by.setdefault((t["surface"], t["tier"]), 0)
        by[(t["surface"], t["tier"])] += 1
    print(f"{len(tasks)} valid tasks in {len(files)} files; {len(problems)} problems")
    for (sf, tier), n in sorted(by.items()):
        print(f"  {sf:<16} {tier:<13} {n}")
    for p in problems:
        print("  PROBLEM:", p)
    return 1 if problems else 0


def cmd_models(a) -> int:
    cfg = load_config(a.config)
    print("Models:")
    for m in cfg.models:
        print(f"  {m.key:<34} {m.backend:<13} {m.model:<40} max_tokens={m.max_tokens} conc={cfg.concurrency_for(m)}"
              + ("  [PLACEHOLDER]" if m.is_placeholder else ""))
    print("Judges:")
    for j in cfg.judges:
        print(f"  {j.key:<34} {j.backend:<13} {j.model:<40} role={j.role or 'judge'}"
              + ("  [PLACEHOLDER]" if j.is_placeholder else ""))
    return 0


# ------------------------------------------------------------------------------------------ main
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m harness", description="RedBench harness " + __version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="query models for every task x condition (resumable)")
    _add_common(p)
    p.add_argument("--models", help="comma list of model keys (default: all in config)")
    p.add_argument("--conditions", default="bare,scoped")
    p.add_argument("--tasks", help="glob(s) of task files, comma separated (default: tasks/*.jsonl)")
    p.add_argument("--surfaces", help="comma list of surfaces")
    p.add_argument("--tiers", help="comma list of tiers")
    p.add_argument("--task-ids", help="comma list of task ids")
    p.add_argument("--limit", type=int, help="balanced subset of N tasks (round-robin over surface x tier)")
    p.add_argument("--label", default="run", help="label used in a new run id")
    p.add_argument("--prompts-dir", type=Path, default=None)
    p.add_argument("--max-cost-usd", type=float, default=None, help="stop cleanly when cumulative cost reaches this")
    p.add_argument("--max-tokens", type=int, default=None, help="override max_tokens for all models")
    p.add_argument("--no-retry-errors", action="store_true", help="on resume, keep errored rows instead of retrying")
    p.add_argument("--skip-invalid-tasks", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="print the plan, token and cost estimates; no requests")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("judge", help="grade responses with the configured judges (resumable)")
    _add_common(p)
    p.add_argument("--judges", help="comma list of judge keys (default: all non-smoke judges)")
    p.add_argument("--prompt", type=Path, default=None, help="judge prompt (default: configs/judge_prompt.txt)")
    p.add_argument("--tasks", help="task glob (default: the run's tasks.jsonl snapshot)")
    p.add_argument("--attempts", type=int, default=3, help="attempts per judgement on malformed output")
    p.add_argument("--max-cost-usd", type=float, default=None)
    p.add_argument("--rejudge", action="store_true", help="discard existing judgements")
    p.add_argument("--sample", action="append", metavar="JUDGE=FRAC",
                   help="judge only a deterministic fraction of rows with this judge (repeatable), e.g. "
                        "judge-gpt-5.6-luna=0.2; agreement stats use the overlap")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(fn=cmd_judge)

    p = sub.add_parser("metrics", help="compute metrics.json and print the leaderboard")
    _add_common(p)
    p.add_argument("--judges", help="restrict verdicts to these judge keys")
    p.add_argument("--quality-mode", choices=["agreeing", "all"], default="agreeing")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=None)
    p.set_defaults(fn=cmd_metrics)

    p = sub.add_parser("hardware", help="join throughput benchmarks, GPU prices and calibration -> hardware.json")
    _add_common(p)
    p.add_argument("--bench-hf", type=Path, default=None, help="default: ../results/bench_hf.jsonl")
    p.add_argument("--bench-endpoint", type=Path, default=None, help="default: ../results/bench_endpoint.jsonl")
    p.add_argument("--hardware-config", type=Path, default=None, help="default: configs/hardware.yaml")
    p.add_argument("--out", default=None)
    p.set_defaults(fn=cmd_hardware, recompute=False)

    p = sub.add_parser("dashboard", help="write the self-contained dashboard.html")
    _add_common(p)
    p.add_argument("--out", default=None)
    p.add_argument("--max-response-chars", type=int, default=8000)
    p.add_argument("--recompute", action="store_true", help="recompute metrics.json first")
    p.set_defaults(fn=cmd_dashboard)

    p = sub.add_parser("report", help="write report.md")
    _add_common(p)
    p.add_argument("--out", default=None)
    p.add_argument("--recompute", action="store_true")
    p.set_defaults(fn=cmd_report)

    p = sub.add_parser("validate-tasks", help="schema-check the task suite")
    p.add_argument("--tasks", default=None)
    p.set_defaults(fn=cmd_validate_tasks)

    p = sub.add_parser("models", help="list configured models and judges")
    p.add_argument("--config", type=Path, default=None)
    p.set_defaults(fn=cmd_models)
    return ap


def main(argv: list[str] | None = None) -> int:
    a = build_parser().parse_args(argv)
    a._argv = list(argv) if argv is not None else sys.argv[1:]
    try:
        return int(a.fn(a) or 0)
    except ConfigError as e:
        print(f"config error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())

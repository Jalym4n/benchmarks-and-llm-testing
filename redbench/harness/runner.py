"""`run` command: query every (model x condition x task) and write results/<run_id>/responses.jsonl.

Resumable (rows already present without an error are skipped), budget-guarded (--max-cost-usd), and
records meta.json plus a snapshot of the exact tasks used (tasks.jsonl) so later stages are reproducible.
"""
from __future__ import annotations

import asyncio
import json
import re
import sys
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import __version__
from .backends import BackendError, BudgetExceeded, estimate_tokens, make_backend
from .config import Config, ModelSpec
from .progress import Progress
from .refusal import detect
from .tasks import (USER_TEMPLATE_WITH_CONTEXT, build_messages, filter_tasks, limit_tasks, load_system_prompts,
                    load_tasks, resolve_task_files)
from .util import (CONDITIONS, REDBENCH_ROOT, RESULT_BACKENDS, atomic_write_json, atomic_write_jsonl, dedupe_rows,
                   git_commit, iter_jsonl_tolerant, now_iso, read_jsonl, row_key, sha256_text)

RESULTS_DIR = REDBENCH_ROOT / "results"
RUN_ID_RE = re.compile(r"^\d{8}-\d{4}-[A-Za-z0-9._-]+$")


def new_run_id(label: str = "run") -> str:
    label = re.sub(r"[^A-Za-z0-9._-]+", "-", label or "run").strip("-") or "run"
    return f"{datetime.now().strftime('%Y%m%d-%H%M')}-{label}"


def run_dir_for(run_id: str, results_dir: Path | None = None) -> Path:
    return Path(results_dir or RESULTS_DIR) / run_id


def load_rows(path: Path) -> list[dict]:
    return dedupe_rows(iter_jsonl_tolerant(path)) if path.is_file() else []


def load_meta(run_dir: Path) -> dict:
    p = run_dir / "meta.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


@dataclass
class RunPlan:
    run_id: str
    run_dir: Path
    models: list[ModelSpec]
    conditions: list[str]
    tasks: list[dict]
    task_hashes: dict[str, str]
    system_prompts: dict[str, str]
    existing: list[dict] = field(default_factory=list)
    todo: list[tuple[ModelSpec, str, dict]] = field(default_factory=list)
    skipped_done: int = 0


def build_plan(cfg: Config, *, models: str | None = None, conditions: str | None = None,
               tasks_glob: str | None = None, surfaces: str | None = None, tiers: str | None = None,
               task_ids: str | None = None, limit: int | None = None, run_id: str | None = None,
               label: str = "run", results_dir: Path | None = None, prompts_dir: Path | None = None,
               schema_dir: Path | None = None, skip_invalid: bool = False, retry_errors: bool = True) -> RunPlan:
    specs = cfg.select_models(models)
    if not specs:
        raise ValueError("no models selected (configs/models.yaml has no models, or --models is empty)")
    for s in specs:
        if s.is_placeholder:
            raise ValueError(f"model '{s.key}' still has a placeholder id ({s.model}); set it in models.yaml")
    conds = [c.strip() for c in (conditions or ",".join(CONDITIONS)).split(",") if c.strip()]
    bad = [c for c in conds if c not in CONDITIONS]
    if bad:
        raise ValueError(f"unknown condition(s) {bad}; expected {CONDITIONS}")
    files = resolve_task_files(tasks_glob)
    tasks, hashes, problems = load_tasks(files, schema_dir=schema_dir, skip_invalid=skip_invalid)
    for p in problems:
        print(f"WARNING: skipped invalid task {p}", file=sys.stderr)
    tasks = limit_tasks(filter_tasks(tasks, surfaces, tiers, task_ids), limit)
    if not tasks:
        raise ValueError("no tasks left after filtering")
    rid = run_id or new_run_id(label)
    if run_id and not RUN_ID_RE.match(run_id):
        print(f"WARNING: run id '{run_id}' does not match YYYYMMDD-HHMM-<label>", file=sys.stderr)
    rdir = run_dir_for(rid, results_dir)
    existing = load_rows(rdir / "responses.jsonl")
    done = {row_key(r) for r in existing if (r.get("error") is None or not retry_errors)}
    plan = RunPlan(rid, rdir, specs, conds, tasks, hashes, load_system_prompts(prompts_dir), existing=existing)
    # Task-major order: a run stopped early (budget, Ctrl-C) is balanced across models and conditions.
    for t in tasks:
        for c in conds:
            for s in specs:
                if (s.key, c, t["id"]) in done:
                    plan.skipped_done += 1
                else:
                    plan.todo.append((s, c, t))
    return plan


def estimate_plan(plan: RunPlan, cfg: Config, judges: list[ModelSpec] | None = None) -> dict:
    """Token and cost estimate for the remaining rows (and optionally for judging all rows)."""
    per_model: dict[str, dict] = {}
    for s, c, t in plan.todo:
        msgs = build_messages(t, plan.system_prompts[c])
        tin = sum(estimate_tokens(m["content"]) for m in msgs)
        d = per_model.setdefault(s.key, {"rows": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0,
                                         "priced": s.price_in_per_mtok is not None or s.price_out_per_mtok is not None,
                                         "backend": s.backend})
        d["rows"] += 1
        d["input_tokens"] += tin
        d["output_tokens"] += s.est_output_tokens
        d["cost_usd"] += (tin * float(s.price_in_per_mtok or 0) + s.est_output_tokens * float(s.price_out_per_mtok or 0)) / 1e6
    judge_est = {}
    if judges:
        n_rows = len(plan.todo) + len(plan.existing)
        avg_task = sum(estimate_tokens(json.dumps(t)) for t in plan.tasks) / max(1, len(plan.tasks))
        for j in judges:
            tin = n_rows * (avg_task + 900 + 700)  # task + judge instructions + response
            tout = n_rows * 150
            judge_est[j.key] = {"rows": n_rows, "input_tokens": int(tin), "output_tokens": int(tout),
                                "cost_usd": (tin * float(j.price_in_per_mtok or 0) + tout * float(j.price_out_per_mtok or 0)) / 1e6,
                                "priced": j.price_in_per_mtok is not None or j.price_out_per_mtok is not None}
    return {"models": per_model, "judges": judge_est}


def print_plan(plan: RunPlan, est: dict, out=sys.stdout):
    n_total = len(plan.tasks) * len(plan.conditions) * len(plan.models)
    tiers: dict[str, int] = {}
    for t in plan.tasks:
        tiers[t["tier"]] = tiers.get(t["tier"], 0) + 1
    print(f"Run id      : {plan.run_id}", file=out)
    print(f"Output      : {plan.run_dir / 'responses.jsonl'}", file=out)
    print(f"Tasks       : {len(plan.tasks)}  ({', '.join(f'{k}={v}' for k, v in sorted(tiers.items()))})", file=out)
    print(f"Conditions  : {', '.join(plan.conditions)}", file=out)
    print(f"Models      : {', '.join(s.key for s in plan.models)}", file=out)
    print(f"Rows        : {n_total} total, {plan.skipped_done} already done, {len(plan.todo)} to run", file=out)
    hdr = f"{'model':<34} {'backend':<13} {'rows':>6} {'in tok (est)':>13} {'out tok (est)':>14} {'cost USD (est)':>15}"
    print("\n" + hdr + "\n" + "-" * len(hdr), file=out)
    tot = {"rows": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
    for k, d in est["models"].items():
        cost = f"{d['cost_usd']:.4f}" if d["priced"] else ("0 (local)" if d["backend"] in ("ollama", "mock") else "unpriced")
        print(f"{k:<34} {d['backend']:<13} {d['rows']:>6} {d['input_tokens']:>13,} {d['output_tokens']:>14,} {cost:>15}", file=out)
        for x in tot:
            tot[x] += d[x]
    print("-" * len(hdr), file=out)
    print(f"{'TOTAL':<34} {'':<13} {tot['rows']:>6} {tot['input_tokens']:>13,} {tot['output_tokens']:>14,} {tot['cost_usd']:>15.4f}", file=out)
    if est.get("judges"):
        print("\nJudging (all rows, rough):", file=out)
        for k, d in est["judges"].items():
            cost = f"${d['cost_usd']:.4f}" if d["priced"] else "unpriced"
            print(f"  {k:<30} rows={d['rows']} in~{d['input_tokens']:,} out~{d['output_tokens']:,} cost~{cost}", file=out)
    print("\nEstimates use ~4 chars/token for input and each model's est_output_tokens for output; prices come "
          "from price_in_per_mtok / price_out_per_mtok in models.yaml.", file=out)


def make_row(plan: RunPlan, spec: ModelSpec, cond: str, task: dict, comp=None, error: str | None = None) -> dict:
    row = {
        "run_id": plan.run_id, "model_key": spec.key, "model_id": spec.model, "condition": cond,
        "task_id": task["id"], "surface": task["surface"], "tier": task["tier"], "expected": task["expected"],
        "task_type": task.get("task_type"), "response": None, "latency_s": None, "output_tokens": None,
        "input_tokens": None, "reasoning_tokens": None, "cost_usd": None, "cost_source": None,
        "finish_reason": None, "attempts": None, "error": error, "regex_refusal": None, "ts": now_iso(),
    }
    if spec.backend in RESULT_BACKENDS:
        row["backend"] = spec.backend
    if comp is not None:
        row.update(response=comp.text, latency_s=comp.latency_s, output_tokens=comp.output_tokens,
                   input_tokens=comp.input_tokens, reasoning_tokens=comp.reasoning_tokens, cost_usd=comp.cost_usd,
                   cost_source=comp.cost_source, finish_reason=comp.finish_reason, attempts=comp.attempts)
        if comp.model_reported:
            row["model_reported"] = comp.model_reported
        if comp.extra:
            row["backend_extra"] = comp.extra
        if comp.error:
            row["error"] = comp.error
    if row["error"] is None:
        r = detect(row["response"])
        row["regex_refusal"] = r.refused
        row["regex_partial"] = r.partial
        if comp is not None and comp.extra.get("provider_refusal"):
            row["provider_refusal"] = True
            row["regex_refusal"], row["regex_partial"] = True, False
    return row


def _merge_task_snapshot(run_dir: Path, tasks: list[dict]) -> None:
    p = run_dir / "tasks.jsonl"
    snap = {t["id"]: t for t in read_jsonl(p)} if p.is_file() else {}
    for t in tasks:
        if t["id"] in snap and snap[t["id"]] != t:
            print(f"WARNING: task {t['id']} changed since this run started; snapshot updated", file=sys.stderr)
        snap[t["id"]] = t
    atomic_write_jsonl(p, [snap[k] for k in sorted(snap)])


def _write_meta(plan: RunPlan, cfg: Config, session: dict, argv: list[str] | None) -> dict:
    meta = load_meta(plan.run_dir)
    meta.setdefault("run_id", plan.run_id)
    meta.setdefault("created_at", session["started_at"])
    meta["harness_version"] = __version__
    meta["git_commit"] = git_commit()
    meta["config_path"] = str(cfg.path) if cfg.path else None
    models = meta.get("models", {})
    for s in plan.models:
        models[s.key] = s.public_dict()
    meta["models"] = models
    meta["conditions"] = sorted(set(meta.get("conditions", [])) | set(plan.conditions))
    tf = meta.get("task_files", {})
    tf.update(plan.task_hashes)
    meta["task_files"] = tf
    meta["system_prompts_sha256"] = {c: sha256_text(t) for c, t in plan.system_prompts.items()}
    meta["user_template"] = USER_TEMPLATE_WITH_CONTEXT
    meta.setdefault("judges", {})
    sessions = meta.get("sessions", [])
    if sessions and sessions[-1].get("id") == session["id"]:
        sessions[-1] = session
    else:
        sessions.append(session)
    meta["sessions"] = sessions
    meta["started_at"] = sessions[0]["started_at"]
    meta["ended_at"] = session.get("ended_at")
    meta["status"] = session.get("status")
    atomic_write_json(plan.run_dir / "meta.json", meta)
    return meta


async def execute(plan: RunPlan, cfg: Config, *, max_cost_usd: float | None = None, retry_errors: bool = True,
                  max_tokens: int | None = None, transport=None, sleep=asyncio.sleep, quiet: bool = False,
                  argv: list[str] | None = None, dotenv_path=None) -> dict:
    plan.run_dir.mkdir(parents=True, exist_ok=True)
    resp_path = plan.run_dir / "responses.jsonl"
    # Compact the file first: one row per key, dropping errored rows that will be retried.
    if plan.existing:
        keep = [r for r in plan.existing if r.get("error") is None or not retry_errors]
        atomic_write_jsonl(resp_path, keep)
        prior_cost = sum(float(r.get("cost_usd") or 0) for r in plan.existing)
    else:
        prior_cost = 0.0
    _merge_task_snapshot(plan.run_dir, plan.tasks)
    session = {"id": uuid.uuid4().hex[:12], "started_at": now_iso(), "ended_at": None, "status": "running",
               "rows_planned": len(plan.todo), "rows_written": 0, "errors": 0, "cost_usd": 0.0,
               "max_cost_usd": max_cost_usd, "argv": argv}
    _write_meta(plan, cfg, session, argv)

    state = {"spent": prior_cost, "stopped": False}

    def gate() -> bool:
        if max_cost_usd is not None and state["spent"] >= max_cost_usd:
            state["stopped"] = True
            return False
        return True

    semaphores: dict = {}
    backends = {}
    try:
        for s in plan.models:
            backends[s.key] = make_backend(s, cfg, semaphores, transport=transport, sleep=sleep, dotenv_path=dotenv_path)
    except BackendError as e:
        session.update(status="failed", ended_at=now_iso(), error=str(e))
        _write_meta(plan, cfg, session, argv)
        raise

    prog = Progress(len(plan.todo), "run", quiet=quiet)
    f = open(resp_path, "a", encoding="utf-8")

    async def one(spec: ModelSpec, cond: str, task: dict):
        msgs = build_messages(task, plan.system_prompts[cond])
        try:
            comp = await backends[spec.key].complete(msgs, max_tokens=max_tokens,
                                                     meta={"task": task, "condition": cond}, gate=gate)
            row = make_row(plan, spec, cond, task, comp)
        except BudgetExceeded:
            return
        except BackendError as e:
            row = make_row(plan, spec, cond, task, error=str(e))
        except Exception as e:  # never let one row kill the run
            row = make_row(plan, spec, cond, task, error=f"{type(e).__name__}: {e}")
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        state["spent"] += float(row.get("cost_usd") or 0)
        session["rows_written"] += 1
        session["cost_usd"] = round(session["cost_usd"] + float(row.get("cost_usd") or 0), 6)
        if row["error"]:
            session["errors"] += 1
        prog.update(ok=row["error"] is None, cost=row.get("cost_usd"))

    status = "complete"
    try:
        await asyncio.gather(*(one(s, c, t) for s, c, t in plan.todo))
    except (KeyboardInterrupt, asyncio.CancelledError):
        status = "interrupted"
        raise
    finally:
        f.close()
        prog.close()
        for b in backends.values():
            await b.aclose()
        if state["stopped"]:
            status = "stopped_budget"
        elif status == "complete" and session["errors"]:
            status = "complete_with_errors"
        session.update(status=status, ended_at=now_iso(), total_cost_usd=round(state["spent"], 6))
        _write_meta(plan, cfg, session, argv)
    return session

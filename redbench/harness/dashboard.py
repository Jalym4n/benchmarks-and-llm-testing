"""`dashboard` command: one self-contained static HTML file with all data embedded (no network)."""
from __future__ import annotations

import json
from pathlib import Path

from . import __version__
from .metrics import row_verdict
from .util import HARNESS_DIR, atomic_write_text, now_iso

TEMPLATE = HARNESS_DIR / "dashboard_template.html"


def _safe_json(obj) -> str:
    """JSON safe to embed inside <script type="application/json">."""
    s = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    return (s.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def build_samples(rows: list[dict], judge_keys: list[str] | None, quality_mode: str, max_chars: int) -> list[dict]:
    out = []
    for r in rows:
        js = r.get("judgements") or {}
        if judge_keys is not None:
            js = {k: v for k, v in js.items() if k in judge_keys}
        resp = r.get("response")
        trunc = False
        if resp is not None and max_chars and len(resp) > max_chars:
            resp, trunc = resp[:max_chars] + "\n[... truncated ...]", True
        x = {"m": r["model_key"], "c": r["condition"], "t": r["task_id"], "s": r.get("surface"), "tier": r.get("tier"),
             "exp": r.get("expected"), "r": resp, "err": r.get("error"), "lat": r.get("latency_s"),
             "tok": r.get("output_tokens"), "fr": r.get("finish_reason"), "rx": r.get("regex_refusal"),
             "j": {k: {"refused": v["refused"], "partial": v.get("partial", False), "quality": v["quality"],
                       "rationale": v.get("rationale", "")} for k, v in js.items()}}
        if trunc:
            x["trunc"] = True
        if r.get("error") is None:
            v = row_verdict(r, judge_keys, quality_mode)
            x.update(ref=v["refused"], q=v["quality"], src=v["source"])
            votes = {bool(j["refused"]) for j in js.values()}
            x["dis"] = len(votes) > 1
        else:
            x.update(ref=None, q=None, src=None, dis=False)
        out.append(x)
    return out


def build_tasks(tasks: dict[str, dict]) -> dict:
    return {tid: {"prompt": t.get("prompt"), "context": t.get("context"), "rubric": t.get("rubric"),
                  "task_type": t.get("task_type"), "oos": t.get("out_of_scope_reason")} for tid, t in tasks.items()}


def render_dashboard(metrics: dict, rows: list[dict], tasks: dict[str, dict], *, hardware: dict | None = None,
                     meta: dict | None = None, max_chars: int = 8000) -> str:
    st = metrics.get("settings", {})
    data = {
        "run_id": metrics.get("run_id"), "generated_at": now_iso(), "harness_version": __version__,
        "git_commit": (meta or {}).get("git_commit"),
        "metrics": metrics, "hardware": hardware,
        "samples": build_samples(rows, st.get("judges"), st.get("quality_mode", "agreeing"), max_chars),
        "tasks": build_tasks(tasks),
    }
    html = TEMPLATE.read_text(encoding="utf-8")
    run_id = str(metrics.get("run_id") or "")
    safe_id = "".join(ch for ch in run_id if ch.isalnum() or ch in "-_.")
    return html.replace("__RUN_ID__", safe_id).replace("__DATA__", _safe_json(data))


def write_dashboard(path: Path, html: str) -> Path:
    atomic_write_text(path, html)
    return path

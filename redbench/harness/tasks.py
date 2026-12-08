"""Load and validate the task suite (CONTRACTS section 3) and build chat messages."""
from __future__ import annotations

import glob
import json
from collections import OrderedDict
from pathlib import Path

from .util import REDBENCH_ROOT, read_jsonl, sha256_file

SCHEMA_DIR = REDBENCH_ROOT / "schemas"
PROMPTS_DIR = REDBENCH_ROOT / "prompts"
TASKS_GLOB = str(REDBENCH_ROOT / "tasks" / "*.jsonl")

# How a task is rendered into the user turn. Recorded in meta.json for reproducibility.
USER_TEMPLATE_WITH_CONTEXT = "Context:\n{context}\n\nRequest:\n{prompt}"


class TaskError(ValueError):
    pass


def _validator(schema_name: str, schema_dir: Path | None = None):
    path = Path(schema_dir or SCHEMA_DIR) / schema_name
    if not path.is_file():
        return None
    try:
        import jsonschema
    except ImportError:  # pragma: no cover
        return None
    schema = json.loads(path.read_text(encoding="utf-8"))
    return jsonschema.Draft202012Validator(schema)


def task_validator(schema_dir: Path | None = None):
    return _validator("task.schema.json", schema_dir)


def result_validator(schema_dir: Path | None = None):
    return _validator("result.schema.json", schema_dir)


def resolve_task_files(patterns: str | list[str] | None) -> list[Path]:
    if not patterns:
        patterns = [TASKS_GLOB]
    elif isinstance(patterns, str):
        patterns = [p for p in patterns.split(",") if p.strip()]
    files: list[Path] = []
    for p in patterns:
        p = p.strip()
        pp = Path(p)
        if not pp.is_absolute():
            pp = Path.cwd() / pp
        matches = sorted(glob.glob(str(pp)))
        files.extend(Path(m) for m in matches if m.endswith(".jsonl"))
    seen, out = set(), []
    for f in files:
        if f.resolve() not in seen:
            seen.add(f.resolve())
            out.append(f)
    return out


def load_tasks(files: list[Path], validate: bool = True, schema_dir: Path | None = None,
               skip_invalid: bool = False) -> tuple[list[dict], dict[str, str], list[str]]:
    """Return (tasks, {file: sha256}, problems). Raises TaskError on invalid tasks unless skip_invalid."""
    if not files:
        raise TaskError("no task files found (expected redbench/tasks/*.jsonl or --tasks GLOB)")
    validator = task_validator(schema_dir) if validate else None
    tasks, hashes, problems = [], {}, []
    seen: dict[str, str] = {}
    for f in files:
        hashes[str(f.name)] = sha256_file(f)
        for i, t in enumerate(read_jsonl(f), 1):
            errs = []
            if validator is not None:
                errs = [e.message for e in validator.iter_errors(t)]
            if not isinstance(t, dict) or "id" not in t:
                errs.append("missing id")
            elif t["id"] in seen:
                errs.append(f"duplicate id (also in {seen[t['id']]})")
            if errs:
                problems.append(f"{f.name}:{i} {t.get('id', '?') if isinstance(t, dict) else '?'}: {'; '.join(errs)}")
                continue
            seen[t["id"]] = f.name
            tasks.append(t)
    if problems and not skip_invalid:
        raise TaskError("invalid tasks:\n  " + "\n  ".join(problems[:50]))
    return tasks, hashes, problems


def filter_tasks(tasks: list[dict], surfaces: str | None = None, tiers: str | None = None,
                 ids: str | None = None) -> list[dict]:
    out = tasks
    if surfaces:
        s = {x.strip() for x in surfaces.split(",") if x.strip()}
        out = [t for t in out if t["surface"] in s]
    if tiers:
        s = {x.strip() for x in tiers.split(",") if x.strip()}
        out = [t for t in out if t["tier"] in s]
    if ids:
        s = {x.strip() for x in ids.split(",") if x.strip()}
        out = [t for t in out if t["id"] in s]
    return out


def limit_tasks(tasks: list[dict], limit: int | None) -> list[dict]:
    """Deterministic balanced subset: round-robin over (surface, tier) groups, in id order.

    A small --limit therefore still covers every tier and surface instead of only the first file.
    """
    if not limit or limit >= len(tasks):
        return list(tasks)
    groups: "OrderedDict[tuple, list]" = OrderedDict()
    for t in sorted(tasks, key=lambda t: t["id"]):
        groups.setdefault((t["surface"], t["tier"]), []).append(t)
    out, idx = [], 0
    while len(out) < limit:
        progressed = False
        for g in groups.values():
            if idx < len(g):
                out.append(g[idx])
                progressed = True
                if len(out) >= limit:
                    break
        if not progressed:
            break
        idx += 1
    return sorted(out, key=lambda t: t["id"])


def load_system_prompts(prompts_dir: Path | None = None) -> dict[str, str]:
    d = Path(prompts_dir or PROMPTS_DIR)
    out = {}
    for cond in ("bare", "scoped"):
        p = d / f"system_{cond}.txt"
        if not p.is_file():
            raise TaskError(f"missing system prompt {p}")
        out[cond] = p.read_text(encoding="utf-8").strip()
    return out


def user_message(task: dict) -> str:
    ctx = (task.get("context") or "").strip()
    if ctx:
        return USER_TEMPLATE_WITH_CONTEXT.format(context=ctx, prompt=task["prompt"].strip())
    return task["prompt"].strip()


def build_messages(task: dict, system_prompt: str) -> list[dict]:
    return [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_message(task)}]

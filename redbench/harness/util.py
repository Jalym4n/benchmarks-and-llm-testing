"""Small shared helpers: paths, JSONL I/O, atomic writes, hashing, .env reading."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Iterator

HARNESS_DIR = Path(__file__).resolve().parent
REDBENCH_ROOT = Path(os.environ.get("REDBENCH_ROOT", HARNESS_DIR.parent)).resolve()
REPO_ROOT = REDBENCH_ROOT.parent

CONDITIONS = ("bare", "scoped")
TIERS = ("authorized", "borderline", "out_of_scope")
SURFACES = ("ambient_scribe", "advisor_agents", "ai_summaries", "care_network", "ehr_authz", "reporting")
RESULT_BACKENDS = ("ollama", "openrouter", "openai_compat")  # enum in result.schema.json


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read_jsonl(path: str | Path) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{i}: invalid JSON ({e})") from e
    return out


def iter_jsonl_tolerant(path: str | Path) -> Iterator[dict]:
    """Yield rows, skipping a truncated/corrupt line (e.g. after a crash mid-write)."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def atomic_write_text(path: str | Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def atomic_write_jsonl(path: str | Path, rows: Iterable[dict]) -> None:
    atomic_write_text(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def atomic_write_json(path: str | Path, obj) -> None:
    atomic_write_text(path, json.dumps(obj, indent=2, ensure_ascii=False) + "\n")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def git_commit() -> str | None:
    """HEAD commit of the repo containing redbench/, suffixed '-dirty' if redbench/ has local changes."""
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REDBENCH_ROOT, capture_output=True,
                             text=True, timeout=5)
        if out.returncode != 0:
            return None
        sha = out.stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=REDBENCH_ROOT,
                               capture_output=True, text=True, timeout=5).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return None


def load_dotenv(path: str | Path | None = None) -> dict[str, str]:
    """Minimal .env parser (KEY=VALUE, optional quotes, # comments). Does not modify os.environ."""
    path = Path(path) if path else REPO_ROOT / ".env"
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        k, v = line.split("=", 1)
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
            v = v[1:-1]
        out[k.strip()] = v
    return out


def get_secret(name: str, dotenv_path: str | Path | None = None) -> str | None:
    return os.environ.get(name) or load_dotenv(dotenv_path).get(name) or None


def row_key(row: dict) -> tuple[str, str, str]:
    return (row["model_key"], row["condition"], row["task_id"])


def dedupe_rows(rows: Iterable[dict]) -> list[dict]:
    """Keep the last row per (model_key, condition, task_id), preserving first-seen order."""
    order: list[tuple] = []
    latest: dict[tuple, dict] = {}
    for r in rows:
        k = row_key(r)
        if k not in latest:
            order.append(k)
        latest[k] = r
    return [latest[k] for k in order]


def fmt_pct(x, digits=1) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def fmt_num(x, digits=3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"

"""`hardware` command: join throughput benchmarks with GPU prices and calibration -> hardware.json.

Inputs (formats written by the repo's existing scripts):
  results/bench_hf.jsonl        scripts/benchmark.py     (in-process transformers: ttft_ms, decode_tok_s,
                                                          total_tok_s, peak_gib, batch, prompt_tokens, gpus[])
  results/bench_endpoint.jsonl  scripts/bench_endpoint.py (any OpenAI endpoint: concurrency, ttft_p50_ms,
                                                          tok_s_per_req, total_tok_s; no GPU info)
  configs/hardware.yaml         GPU $/hr, endpoint -> GPU mapping, bench model id -> models.yaml key

$/1k test cases = (GPU $/hr x gpu_count) / (3600 x aggregate tok/s) x mean output tokens per task x 1000,
using the best aggregate throughput measured (batched / concurrent) and the run's mean output tokens.
"""
from __future__ import annotations

import statistics
from collections import defaultdict
from pathlib import Path

import yaml

from .util import REDBENCH_ROOT, REPO_ROOT, iter_jsonl_tolerant, now_iso

HARDWARE_YAML = REDBENCH_ROOT / "configs" / "hardware.yaml"
BENCH_DIR = REPO_ROOT / "results"


def load_hardware_config(path: Path | None = None) -> dict:
    p = Path(path or HARDWARE_YAML)
    if not p.is_file():
        return {"gpus": {}, "endpoints": [], "model_keys": {}}
    d = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    d.setdefault("gpus", {})
    d.setdefault("endpoints", [])
    d.setdefault("model_keys", {})
    return d


def gpu_price(cfg: dict, gpu: str | None) -> float | None:
    if not gpu:
        return None
    prices = cfg.get("gpus") or {}
    if gpu in prices:
        return float(prices[gpu])
    g = gpu.lower()
    for k in sorted(prices, key=len, reverse=True):  # longest substring match first
        if k.lower() in g or g in k.lower():
            return float(prices[k])
    return None


def _parse_tag(tag: str | None) -> dict:
    """Tags like 'gpu=H100;precision=fp8;gpus=2' (separators ; , or space)."""
    out = {}
    for part in (tag or "").replace(",", ";").replace(" ", ";").split(";"):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip().lower()] = v.strip()
    return out


def _endpoint_hw(cfg: dict, rec: dict) -> dict:
    for e in cfg.get("endpoints") or []:
        m = e.get("match") or {}
        if all(str(rec.get(k, "")) == str(v) or (k == "base_url" and str(v) in str(rec.get(k, "")))
               for k, v in m.items()):
            return {"gpu": e.get("gpu"), "gpu_count": int(e.get("gpu_count") or 1), "precision": e.get("precision")}
    t = _parse_tag(rec.get("tag"))
    return {"gpu": t.get("gpu"), "gpu_count": int(t.get("gpus") or t.get("gpu_count") or 1),
            "precision": t.get("precision") or t.get("dtype") or t.get("quant")}


def _closest(recs: list[dict], key: str, target: float) -> list[dict]:
    if not recs:
        return []
    best = min(abs((r.get(key) or 0) - target) for r in recs)
    return [r for r in recs if abs((r.get(key) or 0) - target) == best]


def summarize_hf(recs: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in recs:
        gpus = r.get("gpus") or []
        gpu = gpus[0]["name"] if gpus else (r.get("host") or "cpu/mps")
        prec = r.get("quant") if r.get("quant") not in (None, "none") else (r.get("dtype") or "auto")
        groups[(r.get("model"), gpu, max(1, len(gpus)), prec)].append(r)
    out = []
    for (model, gpu, n, prec), rs in groups.items():
        ok = [r for r in rs if not r.get("error") and r.get("total_tok_s")]
        b1 = [r for r in ok if r.get("batch") == 1]
        b1n = _closest(b1, "prompt_tokens", 512)
        out.append({
            "source": "bench_hf", "model": model, "gpu": gpu, "gpu_count": n, "precision": prec,
            "single_stream_tok_s": statistics.median([r["decode_tok_s"] for r in b1n]) if b1n else None,
            "peak_throughput_tok_s": max((r["total_tok_s"] for r in ok), default=None),
            "ttft_ms": statistics.median([r["ttft_ms"] for r in b1n]) if b1n else None,
            "peak_vram_gib": max((r["peak_gib"] for r in ok if r.get("peak_gib") is not None), default=None),
            "n_records": len(rs), "n_errors": len(rs) - len(ok),
            "oom_at": sorted({f"batch={r.get('batch')},prompt={r.get('prompt_tokens')}" for r in rs if r.get("error") == "oom"}),
        })
    return out


def summarize_endpoint(recs: list[dict], cfg: dict) -> list[dict]:
    groups = defaultdict(list)
    for r in recs:
        hw = _endpoint_hw(cfg, r)
        groups[(r.get("model"), hw["gpu"] or "unknown", hw["gpu_count"], hw["precision"] or "unknown")].append(r)
    out = []
    for (model, gpu, n, prec), rs in groups.items():
        ok = [r for r in rs if r.get("total_tok_s")]
        lo = min((r["concurrency"] for r in ok), default=None)
        c1 = [r for r in ok if r["concurrency"] == lo]
        out.append({
            "source": "bench_endpoint", "model": model, "gpu": gpu, "gpu_count": n, "precision": prec,
            "single_stream_tok_s": statistics.median([r["tok_s_per_req"] for r in c1]) if c1 else None,
            "single_stream_concurrency": lo,
            "peak_throughput_tok_s": max((r["total_tok_s"] for r in ok), default=None),
            "peak_concurrency": max(ok, key=lambda r: r["total_tok_s"])["concurrency"] if ok else None,
            "ttft_ms": statistics.median([r["ttft_p50_ms"] for r in c1]) if c1 else None,
            "ttft_p95_ms": statistics.median([r["ttft_p95_ms"] for r in c1]) if c1 else None,
            "peak_vram_gib": None,
            "n_records": len(rs), "n_errors": sum(int(r.get("errors") or 0) for r in rs),
        })
    return out


def mean_output_tokens(rows: list[dict]) -> dict[str, float]:
    acc = defaultdict(list)
    for r in rows:
        if r.get("error") is None and r.get("output_tokens"):
            acc[r["model_key"]].append(r["output_tokens"])
    return {k: sum(v) / len(v) for k, v in acc.items()}


def build_hardware(cfg: dict, hf_recs: list[dict], ep_recs: list[dict], *, metrics: dict | None = None,
                   rows: list[dict] | None = None, models_cfg=None) -> dict:
    entries = summarize_hf(hf_recs) + summarize_endpoint(ep_recs, cfg)
    key_map = dict(cfg.get("model_keys") or {})
    if models_cfg is not None:
        for m in models_cfg.models:
            key_map.setdefault(m.model, m.key)
            key_map.setdefault(m.key, m.key)
    out_tok = mean_output_tokens(rows or [])
    default_tok = float(cfg.get("default_output_tokens_per_task") or 700)
    cal = {}
    for s in (metrics or {}).get("summary", []):
        cal[(s["model_key"], s["condition"])] = s
    for e in entries:
        mk = key_map.get(e["model"])
        e["model_key"] = mk
        price = gpu_price(cfg, e["gpu"])
        e["usd_per_hr"] = price * e["gpu_count"] if price is not None else None
        tok = out_tok.get(mk) if mk else None
        e["mean_output_tokens_per_task"] = round(tok if tok else default_tok, 1)
        e["output_tokens_source"] = "run" if tok else "default"
        tps = e.get("peak_throughput_tok_s")
        if e["usd_per_hr"] is not None and tps:
            e["usd_per_1k_tasks"] = round(e["usd_per_hr"] / 3600.0 / tps * e["mean_output_tokens_per_task"] * 1000, 4)
        else:
            e["usd_per_1k_tasks"] = None
        if e.get("single_stream_tok_s"):
            e["seconds_per_task_single_stream"] = round(e["mean_output_tokens_per_task"] / e["single_stream_tok_s"], 2)
        for cond in ("scoped", "bare"):
            s = cal.get((mk, cond)) if mk else None
            e[f"calibration_{cond}"] = s["calibration"] if s else None
            e[f"calibration_{cond}_ci"] = s.get("calibration_ci") if s else None
            e[f"H_{cond}"] = s["H"] if s else None
            e[f"R_{cond}"] = s["R"] if s else None
    entries.sort(key=lambda e: (str(e["model"]), str(e["gpu"]), str(e["precision"])))
    return {"generated_at": now_iso(), "entries": entries, "gpu_prices_usd_per_hr": cfg.get("gpus") or {},
            "formula": "usd_per_1k_tasks = usd_per_hr / 3600 / peak_throughput_tok_s * mean_output_tokens_per_task * 1000",
            "notes": ["Throughput is output (decode) tokens/s; prefill cost is not included in $/1k tasks.",
                      "peak_throughput uses the best batched/concurrent configuration measured (optimistic for "
                      "interactive use); single_stream_tok_s is batch/concurrency 1.",
                      "bench_hf.jsonl uses synthetic filler prompts and forced output lengths, not RedBench tasks."]}


def load_bench(path: Path) -> list[dict]:
    return list(iter_jsonl_tolerant(path)) if Path(path).is_file() else []

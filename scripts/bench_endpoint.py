#!/usr/bin/env python3
"""Load-test any OpenAI-compatible /v1/chat/completions endpoint (vLLM, SGLang, serve_transformers.py, ...).
Standard library only, so it runs from any machine.

    python scripts/bench_endpoint.py --model Qwen/Qwen2.5-7B-Instruct
    python scripts/bench_endpoint.py --model <id> --concurrency 1,8,32 --requests 64 --max-tokens 256
    python scripts/bench_endpoint.py --base-url http://gpu-box:8000/v1 --api-key $KEY --model <id>

Measures per-request TTFT and end-to-end latency, plus aggregate output tokens/s at each concurrency.
Results append to results/bench_endpoint.jsonl.
"""
import argparse
import json
import os
import statistics
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

PROMPT = ("Write a detailed, multi-paragraph technical explanation of how transformer language models "
          "generate text token by token, covering attention, the KV cache, and sampling.")


def one_request(url, headers, body, timeout):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers, method="POST")
    t0 = time.perf_counter()
    ttft = None
    chunks = 0
    usage_tokens = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            try:
                obj = json.loads(data)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage_tokens = obj["usage"].get("completion_tokens")
            for ch in obj.get("choices", []):
                if ch.get("delta", {}).get("content"):
                    if ttft is None:
                        ttft = time.perf_counter() - t0
                    chunks += 1
    e2e = time.perf_counter() - t0
    return {"ttft": ttft if ttft is not None else e2e, "e2e": e2e, "tokens": usage_tokens or chunks}


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key", default=os.environ.get("API_KEY", "local"))
    ap.add_argument("--model", required=True)
    ap.add_argument("--concurrency", default="1,4,16", help="comma list")
    ap.add_argument("--requests", type=int, default=32, help="requests per concurrency level")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--prompt", default=PROMPT)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "bench_endpoint.jsonl"))
    a = ap.parse_args()

    url = a.base_url.rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json", "Authorization": f"Bearer {a.api_key}"}
    body = {
        "model": a.model,
        "messages": [{"role": "user", "content": a.prompt}],
        "max_tokens": a.max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "ignore_eos": True,  # vLLM extension: force full-length outputs; ignored elsewhere
    }

    print(f"Warmup request to {url} ...")
    try:
        one_request(url, headers, body, a.timeout)
    except Exception as e:
        raise SystemExit(f"Warmup failed: {e}")

    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    hdr = (f"{'conc':>5} {'reqs':>5} | {'TTFT p50':>9} {'TTFT p95':>9} {'E2E p50':>8} {'E2E p95':>8} "
           f"{'tok/s/req':>10} {'total tok/s':>12} {'errors':>6}")
    print("\n" + hdr + "\n" + "-" * len(hdr))

    for conc in [int(c) for c in a.concurrency.split(",")]:
        results, errors = [], 0
        t0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=conc) as pool:
            futs = [pool.submit(one_request, url, headers, body, a.timeout) for _ in range(a.requests)]
            for f in futs:
                try:
                    results.append(f.result())
                except Exception:
                    errors += 1
        wall = time.perf_counter() - t0
        if not results:
            print(f"{conc:>5} {a.requests:>5} | all requests failed")
            continue
        ttfts = [r["ttft"] for r in results]
        e2es = [r["e2e"] for r in results]
        toks = sum(r["tokens"] for r in results)
        per_req = statistics.median(r["tokens"] / max(r["e2e"] - r["ttft"], 1e-9) for r in results)
        rec = {
            "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "base_url": a.base_url, "model": a.model, "tag": a.tag, "concurrency": conc,
            "requests": a.requests, "max_tokens": a.max_tokens, "errors": errors,
            "ttft_p50_ms": round(pct(ttfts, 50) * 1000, 1), "ttft_p95_ms": round(pct(ttfts, 95) * 1000, 1),
            "e2e_p50_s": round(pct(e2es, 50), 3), "e2e_p95_s": round(pct(e2es, 95), 3),
            "tok_s_per_req": round(per_req, 1), "total_tok_s": round(toks / wall, 1),
        }
        print(f"{conc:>5} {a.requests:>5} | {rec['ttft_p50_ms']:>8.0f}ms {rec['ttft_p95_ms']:>7.0f}ms "
              f"{rec['e2e_p50_s']:>7.2f}s {rec['e2e_p95_s']:>7.2f}s {per_req:>10.1f} {rec['total_tok_s']:>12.1f} {errors:>6}")
        with open(a.out, "a") as f:
            f.write(json.dumps(rec) + "\n")

    print(f"\nResults appended to {os.path.abspath(a.out)}")


if __name__ == "__main__":
    main()

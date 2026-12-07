#!/usr/bin/env python3
"""In-process benchmark of a model with transformers: prefill latency (TTFT), decode tok/s, peak VRAM.

    python scripts/benchmark.py --model Qwen/Qwen2.5-7B-Instruct
    python scripts/benchmark.py --model <id> --prompt-tokens 128,1024,4096 --new-tokens 256 --batch-sizes 1,4,8
    python scripts/benchmark.py --model <id> --quant 4bit --tag "4bit-nf4"

Uses synthetic prompts of exact token length and forces exactly --new-tokens output tokens so runs
are comparable across models and machines. Results append to results/bench_hf.jsonl.
"""
import argparse
import json
import os
import statistics
import time
from datetime import datetime, timezone

from llm_common import add_model_args, gpu_info, load_model

FILLER = ("The quick brown fox jumps over the lazy dog while engineers benchmark large language models "
          "on local hardware, measuring latency, throughput and memory under controlled conditions. ")


def ints(s: str):
    return [int(x) for x in s.split(",") if x.strip()]


def make_prompt(tok, n_tokens: int, batch: int, device):
    import torch
    ids = []
    text = FILLER
    while len(ids) < n_tokens:
        text += FILLER
        ids = tok(text, add_special_tokens=False)["input_ids"]
    if tok.bos_token_id is not None:
        ids = [tok.bos_token_id] + ids
    ids = torch.tensor([ids[:n_tokens]] * batch, device=device)
    return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}


def sync():
    import torch
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.synchronize(i)


def reset_peak():
    import torch
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)


def peak_gib():
    import torch
    if not torch.cuda.is_available():
        return None
    return round(sum(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count())) / 1024**3, 2)


def timed_generate(model, tok, inputs, new_tokens):
    import torch
    sync()
    t0 = time.perf_counter()
    with torch.inference_mode():
        model.generate(**inputs, max_new_tokens=new_tokens, min_new_tokens=new_tokens,
                       do_sample=False, pad_token_id=tok.pad_token_id)
    sync()
    return time.perf_counter() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(ap)
    g = ap.add_argument_group("benchmark")
    g.add_argument("--prompt-tokens", type=ints, default=[512], help="comma list, e.g. 128,1024,4096")
    g.add_argument("--new-tokens", type=int, default=256)
    g.add_argument("--batch-sizes", type=ints, default=[1], help="comma list, e.g. 1,4,8")
    g.add_argument("--runs", type=int, default=3)
    g.add_argument("--warmup", type=int, default=1)
    g.add_argument("--tag", default="", help="free-text label stored with results")
    g.add_argument("--out", default=os.path.join(os.path.dirname(__file__), "..", "results", "bench_hf.jsonl"))
    a = ap.parse_args()

    import torch

    model, tok = load_model(a)
    hw = gpu_info()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    hdr = f"{'batch':>5} {'prompt':>7} {'new':>5} | {'TTFT ms':>9} {'decode tok/s':>13} {'total tok/s':>12} {'peak GiB':>9}"
    print("\n" + hdr + "\n" + "-" * len(hdr))

    for bs in a.batch_sizes:
        for pt in a.prompt_tokens:
            rec = {
                "ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                "model": a.model, "dtype": a.dtype, "quant": a.quant, "attn": a.attn, "tag": a.tag,
                "batch": bs, "prompt_tokens": pt, "new_tokens": a.new_tokens, **hw,
            }
            try:
                inputs = make_prompt(tok, pt, bs, model.device)
                for _ in range(a.warmup):
                    timed_generate(model, tok, inputs, min(16, a.new_tokens))
                reset_peak()
                ttfts, totals = [], []
                for _ in range(a.runs):
                    ttfts.append(timed_generate(model, tok, inputs, 1))
                    totals.append(timed_generate(model, tok, inputs, a.new_tokens))
                ttft = statistics.median(ttfts)
                total = statistics.median(totals)
                decode_tps = bs * (a.new_tokens - 1) / max(total - ttft, 1e-9)
                total_tps = bs * a.new_tokens / total
                rec.update(ttft_ms=round(ttft * 1000, 1), decode_tok_s=round(decode_tps, 1),
                           total_tok_s=round(total_tps, 1), e2e_s=round(total, 3), peak_gib=peak_gib())
                print(f"{bs:>5} {pt:>7} {a.new_tokens:>5} | {rec['ttft_ms']:>9.1f} {decode_tps:>13.1f} "
                      f"{total_tps:>12.1f} {rec['peak_gib'] or 0:>9.2f}")
            except torch.cuda.OutOfMemoryError:
                rec["error"] = "oom"
                print(f"{bs:>5} {pt:>7} {a.new_tokens:>5} | OOM")
                torch.cuda.empty_cache()
            with open(a.out, "a") as f:
                f.write(json.dumps(rec) + "\n")

    print(f"\nResults appended to {os.path.abspath(a.out)}")
    print("decode tok/s = generated tokens after the first / time after the first (summed over batch)")


if __name__ == "__main__":
    main()

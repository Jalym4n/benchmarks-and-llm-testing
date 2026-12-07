#!/usr/bin/env python3
"""Estimate GPU memory needed to run a model: weights + KV cache + overhead.

From a Hub model (reads config.json and the safetensors parameter count, no full download):
    python scripts/estimate_vram.py --model Qwen/Qwen2.5-7B-Instruct --dtype bf16 --context 8192

Manually (no dependencies):
    python scripts/estimate_vram.py --params-b 70 --layers 80 --kv-heads 8 --head-dim 128 \
        --dtype int4 --context 32768 --batch 4

The numbers are estimates. Real usage varies with the framework (vLLM pre-allocates; see GUIDE.md).
"""
import argparse
import json
import sys

BYTES = {"fp32": 4.0, "fp16": 2.0, "bf16": 2.0, "fp8": 1.0, "int8": 1.0, "int4": 0.55}  # int4 incl. scales


def from_hub(model_id: str, revision=None):
    try:
        from huggingface_hub import hf_hub_download, get_safetensors_metadata
    except ImportError:
        sys.exit("huggingface_hub not installed; pip install huggingface_hub or pass values manually")

    with open(hf_hub_download(model_id, "config.json", revision=revision)) as f:
        cfg = json.load(f)
    text_cfg = cfg.get("text_config", cfg) if "num_hidden_layers" not in cfg else cfg

    layers = text_cfg.get("num_hidden_layers") or text_cfg.get("n_layer")
    heads = text_cfg.get("num_attention_heads") or text_cfg.get("n_head")
    kv_heads = text_cfg.get("num_key_value_heads") or heads
    hidden = text_cfg.get("hidden_size") or text_cfg.get("n_embd")
    head_dim = text_cfg.get("head_dim") or (hidden // heads if hidden and heads else None)
    max_ctx = text_cfg.get("max_position_embeddings")

    params = None
    try:
        meta = get_safetensors_metadata(model_id, revision=revision)
        params = sum(meta.parameter_count.values())
    except Exception as e:  # gated repo, no safetensors, old hub version...
        print(f"(could not read parameter count from safetensors metadata: {e.__class__.__name__}); "
              f"pass --params-b")

    return {"params": params, "layers": layers, "kv_heads": kv_heads,
            "head_dim": head_dim, "max_ctx": max_ctx, "arch": cfg.get("architectures")}


def gib(x: float) -> str:
    return f"{x / 1024**3:6.1f} GiB"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="HF repo id (reads config + parameter count)")
    ap.add_argument("--revision")
    ap.add_argument("--params-b", type=float, help="parameters in billions (overrides detected)")
    ap.add_argument("--layers", type=int)
    ap.add_argument("--kv-heads", type=int)
    ap.add_argument("--head-dim", type=int)
    ap.add_argument("--dtype", default="bf16", choices=BYTES, help="weight precision")
    ap.add_argument("--kv-dtype", default="fp16", choices=["fp32", "fp16", "bf16", "fp8"])
    ap.add_argument("--context", type=int, default=4096, help="tokens per sequence (prompt + output)")
    ap.add_argument("--batch", type=int, default=1, help="concurrent sequences")
    ap.add_argument("--overhead", type=float, default=0.15, help="fraction added for activations etc.")
    ap.add_argument("--gpu-mem-gib", type=float, nargs="*", help="your GPU sizes, e.g. 24 24, to check fit")
    a = ap.parse_args()

    info = {"params": None, "layers": None, "kv_heads": None, "head_dim": None, "max_ctx": None, "arch": None}
    if a.model:
        info.update(from_hub(a.model, a.revision))
    if a.params_b:
        info["params"] = a.params_b * 1e9
    for k in ("layers", "kv_heads", "head_dim"):
        if getattr(a, k):
            info[k] = getattr(a, k)

    if not info["params"]:
        sys.exit("Parameter count unknown. Pass --params-b.")

    weights = info["params"] * BYTES[a.dtype]
    if all(info[k] for k in ("layers", "kv_heads", "head_dim")):
        kv_per_token = 2 * info["layers"] * info["kv_heads"] * info["head_dim"] * BYTES[a.kv_dtype]
        kv = kv_per_token * a.context * a.batch
    else:
        kv_per_token, kv = None, 0.0
        print("NOTE: layers/kv-heads/head-dim unknown, so the KV cache is not included.")
    overhead = (weights + kv) * a.overhead
    cuda_ctx = 0.75 * 1024**3
    total = weights + kv + overhead + cuda_ctx

    print()
    if a.model:
        print(f"model         {a.model}  {info['arch'] or ''}")
    print(f"parameters    {info['params'] / 1e9:.2f} B")
    if info["layers"]:
        print(f"arch          layers={info['layers']} kv_heads={info['kv_heads']} head_dim={info['head_dim']}"
              + (f" max_ctx={info['max_ctx']}" if info["max_ctx"] else ""))
    if info["max_ctx"] and a.context > info["max_ctx"]:
        print(f"WARNING: --context {a.context} exceeds the model's max_position_embeddings ({info['max_ctx']})")
    print(f"settings      weights={a.dtype} kv={a.kv_dtype} context={a.context} batch={a.batch}")
    print("-" * 48)
    print(f"weights       {gib(weights)}")
    if kv_per_token:
        print(f"KV cache      {gib(kv)}   ({kv_per_token / 1024:.0f} KiB/token)")
    print(f"overhead      {gib(overhead)}   ({a.overhead:.0%})")
    print(f"CUDA context  {gib(cuda_ctx)}")
    print("-" * 48)
    print(f"TOTAL         {gib(total)}")

    if a.gpu_mem_gib:
        cap = sum(a.gpu_mem_gib) * 1024**3
        verdict = "fits" if total <= cap * 0.9 else ("tight" if total <= cap else "DOES NOT FIT")
        print(f"available     {gib(cap)} across {len(a.gpu_mem_gib)} GPU(s) -> {verdict}")

    print("\nOther precisions (weights only):  " +
          "  ".join(f"{d}: {info['params'] * BYTES[d] / 1024**3:.1f}G" for d in ("bf16", "fp8", "int4")))


if __name__ == "__main__":
    main()

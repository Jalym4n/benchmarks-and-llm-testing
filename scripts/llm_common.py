"""Shared model-loading helpers used by run_inference.py, benchmark.py and serve_transformers.py.

Keeps dtype / quantization / attention / device-placement logic in one place so every script
behaves the same way on different hardware.
"""
from __future__ import annotations

import argparse
import os
import time

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def add_model_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("model loading")
    g.add_argument("--model", required=True, help="Hugging Face repo id or local path")
    g.add_argument("--revision", default=None, help="Branch / tag / commit on the Hub")
    g.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16", "fp32"],
                   help="auto = bf16 if the GPU supports it, else fp16 (fp32 on CPU)")
    g.add_argument("--quant", default="none", choices=["none", "8bit", "4bit"],
                   help="On-the-fly bitsandbytes quantization (CUDA only)")
    g.add_argument("--device-map", default="auto",
                   help="'auto' (spread over GPUs, then CPU), 'cuda:0', 'cpu', ...")
    g.add_argument("--max-memory", default=None,
                   help="Per-device cap, e.g. '0=22GiB,1=22GiB,cpu=64GiB'")
    g.add_argument("--attn", default="sdpa", choices=["sdpa", "flash_attention_2", "eager"],
                   help="Attention implementation (flash_attention_2 needs flash-attn + Ampere+)")
    g.add_argument("--trust-remote-code", action="store_true",
                   help="Allow model repos to run custom Python code. Only for trusted sources!")


def pick_device() -> str:
    import torch
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def resolve_dtype(name: str):
    import torch
    table = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
    if name != "auto":
        return table[name]
    dev = pick_device()
    if dev == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    if dev == "mps":
        return torch.float16
    return torch.float32


def _parse_max_memory(spec: str | None):
    if not spec:
        return None
    out = {}
    for part in spec.split(","):
        k, v = part.split("=")
        k = k.strip()
        out[int(k) if k.isdigit() else k] = v.strip()
    return out


def load_model(args):
    """Return (model, tokenizer) according to the parsed CLI args."""
    import torch
    import transformers
    from packaging.version import Version
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = pick_device()
    dtype = resolve_dtype(args.dtype)

    kwargs = dict(
        revision=args.revision,
        trust_remote_code=args.trust_remote_code,
        attn_implementation=args.attn,
        low_cpu_mem_usage=True,
    )
    # transformers >= 4.56 renamed torch_dtype -> dtype
    dtype_key = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"
    kwargs[dtype_key] = dtype

    if args.quant != "none":
        if device != "cuda":
            raise SystemExit("--quant requires an NVIDIA GPU (bitsandbytes).")
        from transformers import BitsAndBytesConfig
        if args.quant == "4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
            )
        else:
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

    if device == "cuda":
        kwargs["device_map"] = args.device_map
        mm = _parse_max_memory(args.max_memory)
        if mm:
            kwargs["max_memory"] = mm

    print(f"[load] {args.model} | device={device} dtype={str(dtype).split('.')[-1]} "
          f"quant={args.quant} attn={args.attn}", flush=True)
    t0 = time.perf_counter()
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision,
                                        trust_remote_code=args.trust_remote_code)
    model = AutoModelForCausalLM.from_pretrained(args.model, **kwargs)
    if device != "cuda":
        model.to(device)
    model.eval()

    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    print(f"[load] done in {time.perf_counter() - t0:.1f}s", flush=True)
    _report_placement(model)
    return model, tok


def _report_placement(model) -> None:
    import torch
    dmap = getattr(model, "hf_device_map", None)
    if dmap:
        devices = sorted({str(v) for v in dmap.values()})
        print(f"[load] device map uses: {', '.join(devices)}")
        if any(d in ("cpu", "disk") for d in devices):
            print("[load] WARNING: some layers are offloaded to CPU/disk. Expect very slow generation. "
                  "Consider --quant 4bit or a smaller model.")
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            used = torch.cuda.memory_allocated(i) / 1024**3
            total = torch.cuda.get_device_properties(i).total_memory / 1024**3
            print(f"[load] GPU{i}: {used:.1f} / {total:.1f} GiB allocated after load")


def build_inputs(tok, messages: list[dict], device):
    """Apply the model's chat template if it has one; otherwise fall back to plain text."""
    if getattr(tok, "chat_template", None):
        enc = tok.apply_chat_template(messages, add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True)
    else:
        text = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
        enc = tok(text, return_tensors="pt")
    return {k: v.to(device) for k, v in enc.items()}


def sampling_kwargs(temperature: float, top_p: float) -> dict:
    if temperature <= 0:
        return {"do_sample": False}
    return {"do_sample": True, "temperature": temperature, "top_p": top_p}


def gpu_info() -> dict:
    """Small hardware/software fingerprint attached to benchmark results."""
    import platform
    import torch
    info = {
        "host": platform.node(),
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "gpus": [],
    }
    try:
        import transformers
        info["transformers"] = transformers.__version__
    except ImportError:
        pass
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            info["gpus"].append({"name": p.name, "mem_gib": round(p.total_memory / 1024**3, 1),
                                 "cc": f"{p.major}.{p.minor}"})
    return info

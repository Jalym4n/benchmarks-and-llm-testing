#!/usr/bin/env python3
"""Merge a LoRA/QLoRA adapter into its base model and save a standalone model (safetensors).

    python scripts/finetune/merge_lora.py --adapter outputs/redteam-qlora/adapter --out models/redteam-7b-merged

The base is loaded in bf16/fp16 (not 4-bit) so the merged weights are full precision.
Needs RAM/VRAM for the full base model. Use --device cpu if the GPU is too small (slower).
"""
import argparse
import json
import os
import shutil


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True)
    ap.add_argument("--base", default=None, help="defaults to base_model_name_or_path in adapter_config.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dtype", default="auto", choices=["auto", "bf16", "fp16"])
    ap.add_argument("--device", default="auto", help="'auto' (GPU if it fits) or 'cpu'")
    a = ap.parse_args()

    import torch
    import transformers
    from packaging.version import Version
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = a.base
    if not base:
        with open(os.path.join(a.adapter, "adapter_config.json")) as f:
            base = json.load(f)["base_model_name_or_path"]
    if a.dtype == "auto":
        dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    else:
        dtype = {"bf16": torch.bfloat16, "fp16": torch.float16}[a.dtype]
    dkey = "dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"

    print(f"base={base}\nadapter={a.adapter}\ndtype={dtype}")
    model = AutoModelForCausalLM.from_pretrained(base, **{dkey: dtype}, device_map=a.device, low_cpu_mem_usage=True)
    model = PeftModel.from_pretrained(model, a.adapter)
    model = model.merge_and_unload()

    tok = AutoTokenizer.from_pretrained(a.adapter if os.path.exists(os.path.join(a.adapter, "tokenizer_config.json"))
                                        else base)
    os.makedirs(a.out, exist_ok=True)
    model.save_pretrained(a.out, safe_serialization=True, max_shard_size="5GB")
    tok.save_pretrained(a.out)

    lineage = os.path.join(os.path.dirname(os.path.normpath(a.adapter)), "lineage.json")
    if os.path.exists(lineage):
        shutil.copy(lineage, os.path.join(a.out, "lineage.json"))
    print(f"Merged model saved to {a.out}. Serve with: ./scripts/serve_vllm.sh {a.out}")


if __name__ == "__main__":
    main()

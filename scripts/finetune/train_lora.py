#!/usr/bin/env python3
"""LoRA / QLoRA supervised fine-tuning with TRL.

    python scripts/finetune/train_lora.py --config configs/finetune/redteam_qlora.yaml
    python scripts/finetune/train_lora.py --config cfg.yaml --set base_model=<id> num_train_epochs=2
    accelerate launch --num_processes 2 scripts/finetune/train_lora.py --config cfg.yaml   # multi-GPU DDP

Output (<output_dir>/): adapter/ (LoRA weights + tokenizer), lineage.json, trainer checkpoints.
Works across TRL/transformers versions by only passing arguments the installed version accepts.
"""
import argparse
import hashlib
import inspect
import json
import os
import platform
import time

DEFAULTS = {
    "base_model": "Qwen/Qwen2.5-7B-Instruct",
    "revision": None,
    "train_file": "data/processed/train.jsonl",
    "eval_file": "data/processed/eval.jsonl",
    "output_dir": "outputs/run",
    "method": "qlora",                 # qlora | lora
    "attn": "sdpa",
    "lora_r": 16,
    "lora_alpha": 32,
    "lora_dropout": 0.05,
    "target_modules": "all-linear",
    "max_length": 2048,
    "num_train_epochs": 3,
    "per_device_train_batch_size": 2,
    "gradient_accumulation_steps": 8,
    "learning_rate": 2e-4,
    "lr_scheduler_type": "cosine",
    "warmup_ratio": 0.03,
    "weight_decay": 0.0,
    "logging_steps": 10,
    "eval_steps": 50,
    "save_steps": 50,
    "save_total_limit": 2,
    "gradient_checkpointing": True,
    "packing": False,
    "assistant_only_loss": False,
    "seed": 42,
    "report_to": "none",               # "tensorboard" / "wandb" (wandb sends data off-box!)
    "trust_remote_code": False,
}


def parse_value(v: str):
    for cast in (int, float):
        try:
            return cast(v)
        except ValueError:
            pass
    return {"true": True, "false": False, "null": None, "none": None}.get(v.lower(), v)


def load_config(path, overrides):
    cfg = dict(DEFAULTS)
    if path:
        import yaml
        with open(path) as f:
            cfg.update(yaml.safe_load(f) or {})
    for item in overrides or []:
        k, v = item.split("=", 1)
        cfg[k] = parse_value(v)
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise SystemExit(f"Unknown config keys: {sorted(unknown)}")
    return cfg


def accepted(fn, kwargs: dict) -> dict:
    params = inspect.signature(fn).parameters
    return {k: v for k, v in kwargs.items() if k in params}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="override config values")
    a = ap.parse_args()
    cfg = load_config(a.config, a.set)

    import torch
    import transformers
    from datasets import load_dataset
    from packaging.version import Version
    from peft import LoraConfig, prepare_model_for_kbit_training
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    import trl
    from trl import SFTConfig, SFTTrainer

    if not torch.cuda.is_available():
        raise SystemExit("Fine-tuning needs an NVIDIA GPU (torch.cuda.is_available() is False).")

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    is_main = local_rank == 0
    bf16 = torch.cuda.is_bf16_supported()
    dtype = torch.bfloat16 if bf16 else torch.float16

    if is_main:
        print(json.dumps(cfg, indent=2))

    tok = AutoTokenizer.from_pretrained(cfg["base_model"], revision=cfg["revision"],
                                        trust_remote_code=cfg["trust_remote_code"])
    if not getattr(tok, "chat_template", None):
        raise SystemExit("Base model has no chat template. Use an instruct model or set tokenizer.chat_template.")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    model_kwargs = {
        "revision": cfg["revision"],
        "attn_implementation": cfg["attn"],
        "trust_remote_code": cfg["trust_remote_code"],
        "device_map": {"": local_rank},
        ("dtype" if Version(transformers.__version__) >= Version("4.56") else "torch_dtype"): dtype,
    }
    if cfg["method"] == "qlora":
        model_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=dtype, bnb_4bit_use_double_quant=True)
    elif cfg["method"] != "lora":
        raise SystemExit("method must be 'qlora' or 'lora'")

    model = AutoModelForCausalLM.from_pretrained(cfg["base_model"], **model_kwargs)
    model.config.use_cache = False
    if cfg["method"] == "qlora":
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=cfg["gradient_checkpointing"])

    peft_config = LoraConfig(
        r=cfg["lora_r"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"],
        target_modules=cfg["target_modules"], bias="none", task_type="CAUSAL_LM")

    files = {"train": cfg["train_file"]}
    has_eval = bool(cfg["eval_file"]) and os.path.exists(cfg["eval_file"])
    if has_eval:
        files["eval"] = cfg["eval_file"]
    ds = load_dataset("json", data_files=files)

    strategy = "steps" if has_eval else "no"
    sft_args = {
        "output_dir": cfg["output_dir"],
        "num_train_epochs": cfg["num_train_epochs"],
        "per_device_train_batch_size": cfg["per_device_train_batch_size"],
        "per_device_eval_batch_size": cfg["per_device_train_batch_size"],
        "gradient_accumulation_steps": cfg["gradient_accumulation_steps"],
        "learning_rate": cfg["learning_rate"],
        "lr_scheduler_type": cfg["lr_scheduler_type"],
        "warmup_ratio": cfg["warmup_ratio"],
        "weight_decay": cfg["weight_decay"],
        "logging_steps": cfg["logging_steps"],
        "eval_strategy": strategy, "evaluation_strategy": strategy,    # name differs across versions
        "eval_steps": cfg["eval_steps"],
        "save_strategy": "steps",
        "save_steps": cfg["save_steps"],
        "save_total_limit": cfg["save_total_limit"],
        "bf16": bf16, "fp16": not bf16,
        "gradient_checkpointing": cfg["gradient_checkpointing"],
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "optim": "paged_adamw_8bit" if cfg["method"] == "qlora" else "adamw_torch",
        "max_length": cfg["max_length"], "max_seq_length": cfg["max_length"],  # renamed in newer TRL
        "packing": cfg["packing"],
        "assistant_only_loss": cfg["assistant_only_loss"],
        "seed": cfg["seed"],
        "report_to": cfg["report_to"],
        "ddp_find_unused_parameters": False,
    }
    args = SFTConfig(**accepted(SFTConfig.__init__, sft_args))

    trainer_kwargs = {
        "model": model,
        "args": args,
        "train_dataset": ds["train"],
        "eval_dataset": ds["eval"] if has_eval else None,
        "peft_config": peft_config,
        "processing_class": tok,   # newer TRL
        "tokenizer": tok,          # older TRL
    }
    trainer_params = inspect.signature(SFTTrainer.__init__).parameters
    if "processing_class" in trainer_params:
        trainer_kwargs.pop("tokenizer")
    trainer = SFTTrainer(**accepted(SFTTrainer.__init__, trainer_kwargs))

    if is_main:
        trainer.model.print_trainable_parameters()
    t0 = time.time()
    trainer.train()
    elapsed = time.time() - t0

    if is_main:
        adapter_dir = os.path.join(cfg["output_dir"], "adapter")
        trainer.save_model(adapter_dir)
        tok.save_pretrained(adapter_dir)
        metrics = {}
        if has_eval:
            metrics = trainer.evaluate()
        lineage = {
            "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "base_model": cfg["base_model"], "revision": cfg["revision"],
            "train_file": cfg["train_file"], "train_sha256": sha256_file(cfg["train_file"]),
            "eval_file": cfg["eval_file"] if has_eval else None,
            "eval_sha256": sha256_file(cfg["eval_file"]) if has_eval else None,
            "config": cfg, "train_seconds": round(elapsed), "final_eval": metrics,
            "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                         "trl": trl.__version__, "python": platform.python_version()},
            "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
        }
        with open(os.path.join(cfg["output_dir"], "lineage.json"), "w") as f:
            json.dump(lineage, f, indent=2, default=str)
        print(f"\nAdapter saved to {adapter_dir}  ({elapsed / 60:.1f} min)")
        if metrics:
            print(f"eval: {metrics}")


if __name__ == "__main__":
    main()

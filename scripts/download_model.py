#!/usr/bin/env python3
"""Download a model from the Hugging Face Hub.

    python scripts/download_model.py Qwen/Qwen2.5-7B-Instruct
    python scripts/download_model.py meta-llama/Llama-3.1-8B-Instruct --local-dir models/llama31-8b
    python scripts/download_model.py some/model --include "*.gguf"     # custom patterns

By default only safetensors weights + config/tokenizer files are fetched, which skips duplicate
.bin/.pth/.gguf copies that many repos also contain.
Gated models: accept the license on the model page, then `hf auth login` or set HF_TOKEN.
"""
import argparse
import os
import sys

DEFAULT_PATTERNS = ["*.json", "*.safetensors", "*.model", "*.tiktoken", "*.txt", "*.py", "tokenizer*"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("repo_id")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--local-dir", default=None, help="download into this folder instead of the HF cache")
    ap.add_argument("--include", nargs="*", default=None, help="glob patterns to download")
    ap.add_argument("--exclude", nargs="*", default=None)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError
    except ImportError:
        sys.exit("pip install huggingface_hub")

    patterns = a.include or DEFAULT_PATTERNS
    print(f"Downloading {a.repo_id} -> {a.local_dir or os.environ.get('HF_HOME', '~/.cache/huggingface')}")
    print(f"patterns: {patterns}")
    try:
        path = snapshot_download(
            repo_id=a.repo_id,
            revision=a.revision,
            local_dir=a.local_dir,
            allow_patterns=patterns,
            ignore_patterns=a.exclude,
            max_workers=a.workers,
        )
    except GatedRepoError:
        sys.exit("Gated model: accept the terms on its Hugging Face page, then `hf auth login` or set HF_TOKEN.")
    except RepositoryNotFoundError:
        sys.exit("Repo not found (typo, private, or needs a token).")

    size = 0
    for root, _, files in os.walk(path):
        for f in files:
            fp = os.path.join(root, f)
            if os.path.isfile(fp):
                size += os.path.getsize(fp)
    has_weights = any(f.endswith((".safetensors", ".gguf", ".bin")) for _, _, fs in os.walk(path) for f in fs)
    print(f"\nDone: {path}  ({size / 1024**3:.1f} GiB)")
    if not has_weights:
        print("WARNING: no weight files matched. The repo may only ship .bin or .gguf files; use --include.")


if __name__ == "__main__":
    main()

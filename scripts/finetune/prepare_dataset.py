#!/usr/bin/env python3
"""Normalize, validate, deduplicate, PHI-gate and split fine-tuning data into chat JSONL.

    python scripts/finetune/prepare_dataset.py data/raw/*.jsonl --out-dir data/processed \
        --system-file configs/finetune/redteam_system_prompt.txt --allow-synthetic

Accepted input record shapes (JSONL):
    {"messages": [{"role": "system"|"user"|"assistant", "content": "..."}, ...]}
    {"prompt": "...", "response": "..."}            (also: "completion" / "output" for the answer)
    {"instruction": "...", "input": "...", "output": "..."}   (Alpaca)

Output: <out-dir>/train.jsonl, <out-dir>/eval.jsonl, <out-dir>/stats.json, all {"messages": [...]}.
Refuses to write if the PHI scan finds anything (fix the data; --skip-phi-gate exists only for
data that has been formally de-identified and reviewed).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from phi_scan import scan_text  # noqa: E402

ROLES = {"system", "user", "assistant"}


def normalize(rec: dict, system: str | None):
    if "messages" in rec:
        msgs = [{"role": m.get("role"), "content": m.get("content")} for m in rec["messages"]]
    elif "instruction" in rec:
        user = rec["instruction"] + (f"\n\n{rec['input']}" if rec.get("input") else "")
        msgs = [{"role": "user", "content": user}, {"role": "assistant", "content": rec.get("output", "")}]
    elif "prompt" in rec:
        ans = rec.get("response") or rec.get("completion") or rec.get("output") or ""
        msgs = [{"role": "user", "content": rec["prompt"]}, {"role": "assistant", "content": ans}]
    else:
        raise ValueError("unrecognized record shape")
    if system and msgs[0]["role"] != "system":
        msgs.insert(0, {"role": "system", "content": system})
    return msgs


def validate(msgs) -> str | None:
    if not msgs:
        return "empty"
    for m in msgs:
        if m["role"] not in ROLES:
            return f"bad role {m['role']!r}"
        if not isinstance(m["content"], str) or not m["content"].strip():
            return "empty content"
    body = msgs[1:] if msgs[0]["role"] == "system" else msgs
    if any(m["role"] == "system" for m in body):
        return "system message not first"
    if not body or body[0]["role"] != "user":
        return "first non-system turn must be user"
    for prev, cur in zip(body, body[1:]):
        if prev["role"] == cur["role"]:
            return "roles must alternate user/assistant"
    if body[-1]["role"] != "assistant":
        return "must end with assistant turn"
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+")
    ap.add_argument("--out-dir", default="data/processed")
    ap.add_argument("--system", default=None, help="system prompt to add where missing")
    ap.add_argument("--system-file", default=None)
    ap.add_argument("--eval-ratio", type=float, default=0.1)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--allow-synthetic", action="store_true", help="ignore synth_phi.py-style fake identifiers")
    ap.add_argument("--skip-phi-gate", action="store_true", help="DANGEROUS: write even if PHI scan finds hits")
    ap.add_argument("--tokenizer", default=None, help="HF id/path to measure token lengths")
    ap.add_argument("--max-tokens", type=int, default=None, help="drop examples longer than this")
    a = ap.parse_args()

    system = a.system
    if a.system_file:
        with open(a.system_file) as f:
            system = f.read().strip()

    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)

    kept, seen = [], set()
    stats = {"read": 0, "invalid": 0, "duplicates": 0, "too_long": 0, "phi_records": 0, "reasons": {}}
    phi_hits = []

    for path in a.inputs:
        with open(path, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                stats["read"] += 1
                try:
                    msgs = normalize(json.loads(line), system)
                    err = validate(msgs)
                except (json.JSONDecodeError, ValueError, KeyError, TypeError, AttributeError) as e:
                    err = f"parse: {e.__class__.__name__}"
                if err:
                    stats["invalid"] += 1
                    stats["reasons"][err] = stats["reasons"].get(err, 0) + 1
                    continue

                key = hashlib.sha256(json.dumps(msgs[1:] if msgs[0]["role"] == "system" else msgs,
                                                sort_keys=True).encode()).hexdigest()
                if key in seen:
                    stats["duplicates"] += 1
                    continue
                seen.add(key)

                if tok is not None:
                    ids = tok.apply_chat_template(msgs, tokenize=True)
                    n = len(ids["input_ids"] if hasattr(ids, "keys") else ids)
                    if a.max_tokens and n > a.max_tokens:
                        stats["too_long"] += 1
                        continue

                hits = [h for m in msgs for h in scan_text(m["content"], a.allow_synthetic, "medium")]
                if hits:
                    stats["phi_records"] += 1
                    phi_hits.append((path, lineno, hits))
                kept.append(msgs)

    if phi_hits:
        print(f"PHI scan: {len(phi_hits)} record(s) contain possible identifiers:")
        for path, lineno, hits in phi_hits[:20]:
            print(f"  {path}:{lineno}  " + ", ".join(sorted({h['type'] for h in hits})))
        if not a.skip_phi_gate:
            print("\nRefusing to write output. Remove or de-identify these records, use synthetic values "
                  "(synth_phi.py + --allow-synthetic), or inspect with phi_scan.py.")
            sys.exit(1)
        print("WARNING: --skip-phi-gate set; writing anyway.")

    random.Random(a.seed).shuffle(kept)
    n_eval = max(1, int(len(kept) * a.eval_ratio)) if len(kept) > 1 else 0
    eval_set, train_set = kept[:n_eval], kept[n_eval:]

    os.makedirs(a.out_dir, exist_ok=True)
    for name, rows in (("train", train_set), ("eval", eval_set)):
        with open(os.path.join(a.out_dir, f"{name}.jsonl"), "w") as f:
            for msgs in rows:
                f.write(json.dumps({"messages": msgs}, ensure_ascii=False) + "\n")

    digest = hashlib.sha256()
    for name in ("train", "eval"):
        with open(os.path.join(a.out_dir, f"{name}.jsonl"), "rb") as f:
            digest.update(f.read())
    stats.update(train=len(train_set), eval=len(eval_set), sha256=digest.hexdigest(), inputs=a.inputs)
    with open(os.path.join(a.out_dir, "stats.json"), "w") as f:
        json.dump(stats, f, indent=2)

    print(json.dumps({k: v for k, v in stats.items() if k != "inputs"}, indent=2))
    if len(train_set) < 100:
        print("NOTE: fewer than 100 training examples. Expect limited effect (see FINETUNING.md section 5.2).")


if __name__ == "__main__":
    main()

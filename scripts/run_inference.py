#!/usr/bin/env python3
"""Run a local LLM with transformers. Streams output to the terminal.

    python scripts/run_inference.py --model Qwen/Qwen2.5-7B-Instruct --prompt "What is a KV cache?"
    python scripts/run_inference.py --model ./models/my-model --interactive --system "You are terse."
    python scripts/run_inference.py --model <id> --quant 4bit --max-new-tokens 1024

Interactive commands: /reset clears history, /exit quits.
"""
import argparse
import time

from llm_common import add_model_args, build_inputs, load_model, sampling_kwargs


def generate(model, tok, messages, a):
    import torch
    from transformers import TextStreamer

    inputs = build_inputs(tok, messages, model.device)
    n_in = inputs["input_ids"].shape[-1]
    streamer = TextStreamer(tok, skip_prompt=True, skip_special_tokens=True)
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(
            **inputs,
            max_new_tokens=a.max_new_tokens,
            repetition_penalty=a.repetition_penalty,
            pad_token_id=tok.pad_token_id,
            streamer=streamer,
            **sampling_kwargs(a.temperature, a.top_p),
        )
    dt = time.perf_counter() - t0
    new_ids = out[0, n_in:]
    n_out = new_ids.shape[-1]
    print(f"\n[{n_in} prompt tok, {n_out} new tok, {dt:.2f}s, {n_out / dt:.1f} tok/s]")
    return tok.decode(new_ids, skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(ap)
    g = ap.add_argument_group("generation")
    g.add_argument("--prompt", help="single prompt (omit with --interactive)")
    g.add_argument("--system", default=None, help="optional system prompt")
    g.add_argument("--interactive", action="store_true")
    g.add_argument("--max-new-tokens", type=int, default=512)
    g.add_argument("--temperature", type=float, default=0.7, help="0 = greedy")
    g.add_argument("--top-p", type=float, default=0.9)
    g.add_argument("--repetition-penalty", type=float, default=1.0)
    g.add_argument("--seed", type=int, default=None)
    a = ap.parse_args()

    if not a.prompt and not a.interactive:
        ap.error("pass --prompt or --interactive")

    if a.seed is not None:
        from transformers import set_seed
        set_seed(a.seed)

    model, tok = load_model(a)
    base = [{"role": "system", "content": a.system}] if a.system else []

    if a.prompt:
        generate(model, tok, base + [{"role": "user", "content": a.prompt}], a)
        if not a.interactive:
            return

    history = list(base)
    print("\nInteractive mode. /reset to clear history, /exit to quit.")
    while True:
        try:
            user = input("\n>>> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in ("/exit", "/quit"):
            break
        if user == "/reset":
            history = list(base)
            print("(history cleared)")
            continue
        history.append({"role": "user", "content": user})
        reply = generate(model, tok, history, a)
        history.append({"role": "assistant", "content": reply})


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Minimal OpenAI-compatible server on top of transformers. Good for development and for models that
vLLM doesn't support yet. Handles ONE generation at a time (no batching); use vLLM for real load.

    python scripts/serve_transformers.py --model Qwen/Qwen2.5-7B-Instruct
    python scripts/serve_transformers.py --model <id> --quant 4bit --port 8001

Endpoints: GET /health, GET /v1/models, POST /v1/chat/completions (supports "stream": true)
"""
import argparse
import json
import threading
import time
import uuid
from typing import List, Optional

from llm_common import add_model_args, build_inputs, load_model, sampling_kwargs


def create_app(model, tok, model_name: str, default_max_tokens: int):
    import torch
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import StreamingResponse
    from pydantic import BaseModel
    from transformers import TextIteratorStreamer

    app = FastAPI(title="local-llm")
    lock = threading.Lock()

    class Message(BaseModel):
        role: str
        content: str

    class ChatRequest(BaseModel):
        model: Optional[str] = None
        messages: List[Message]
        max_tokens: Optional[int] = None
        temperature: float = 0.7
        top_p: float = 1.0
        stream: bool = False

    def _gen_kwargs(req: ChatRequest):
        inputs = build_inputs(tok, [m.model_dump() for m in req.messages], model.device)
        kw = dict(**inputs, max_new_tokens=req.max_tokens or default_max_tokens,
                  pad_token_id=tok.pad_token_id, **sampling_kwargs(req.temperature, req.top_p))
        return inputs["input_ids"].shape[-1], kw

    def _chunk(cid, created, delta, finish=None, usage=None):
        obj = {"id": cid, "object": "chat.completion.chunk", "created": created, "model": model_name,
               "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
        if usage:
            obj["usage"] = usage
        return f"data: {json.dumps(obj)}\n\n"

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [{"id": model_name, "object": "model", "owned_by": "local"}]}

    @app.post("/v1/chat/completions")
    def chat(req: ChatRequest):
        if not req.messages:
            raise HTTPException(400, "messages must not be empty")
        cid = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        if not req.stream:
            with lock:
                n_in, kw = _gen_kwargs(req)
                with torch.inference_mode():
                    out = model.generate(**kw)
            new_ids = out[0, n_in:]
            text = tok.decode(new_ids, skip_special_tokens=True)
            n_out = int(new_ids.shape[-1])
            finish = "length" if n_out >= kw["max_new_tokens"] else "stop"
            return {
                "id": cid, "object": "chat.completion", "created": created, "model": model_name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text},
                             "finish_reason": finish}],
                "usage": {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out},
            }

        def stream():
            with lock:
                n_in, kw = _gen_kwargs(req)
                streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
                kw["streamer"] = streamer

                def run():
                    with torch.inference_mode():
                        model.generate(**kw)

                th = threading.Thread(target=run, daemon=True)
                th.start()
                yield _chunk(cid, created, {"role": "assistant", "content": ""})
                pieces = []
                for piece in streamer:
                    if piece:
                        pieces.append(piece)
                        yield _chunk(cid, created, {"content": piece})
                th.join()
                n_out = len(tok("".join(pieces), add_special_tokens=False)["input_ids"])
                usage = {"prompt_tokens": n_in, "completion_tokens": n_out, "total_tokens": n_in + n_out}
                yield _chunk(cid, created, {}, finish="stop", usage=usage)
                yield "data: [DONE]\n\n"

        return StreamingResponse(stream(), media_type="text/event-stream")

    return app


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_model_args(ap)
    ap.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 only behind a firewall/proxy")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--served-name", default=None, help="model name reported by the API (default: --model)")
    ap.add_argument("--default-max-tokens", type=int, default=512)
    a = ap.parse_args()

    import uvicorn

    model, tok = load_model(a)
    app = create_app(model, tok, a.served_name or a.model, a.default_max_tokens)
    print(f"Serving on http://{a.host}:{a.port}/v1")
    uvicorn.run(app, host=a.host, port=a.port, log_level="info")


if __name__ == "__main__":
    main()

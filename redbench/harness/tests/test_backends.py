import asyncio
import json

import httpx
import pytest

from harness.backends import BackendError, BudgetExceeded, ChatBackend, make_backend, parse_chat_response
from harness.config import Config, ModelSpec


def spec(**kw):
    d = dict(key="k", backend="openrouter", model="vendor/model", max_retries=3, backoff_base_s=1.0, backoff_max_s=60.0)
    d.update(kw)
    return ModelSpec(**d)


def ok_body(content="Hello there", **extra):
    b = {"model": "vendor/model", "choices": [{"message": {"role": "assistant", "content": content},
                                               "finish_reason": "stop"}],
         "usage": {"prompt_tokens": 12, "completion_tokens": 7}}
    b.update(extra)
    return b


class Recorder:
    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, request: httpx.Request):
        self.requests.append(request)
        r = self.responses.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


def run(coro):
    return asyncio.run(coro)


async def _complete(sp, rec, sleeps=None, api_key="sk-test", **kw):
    sleeps = sleeps if sleeps is not None else []

    async def fake_sleep(s):
        sleeps.append(s)

    b = ChatBackend(sp, asyncio.Semaphore(2), api_key=api_key, transport=httpx.MockTransport(rec), sleep=fake_sleep)
    try:
        return await b.complete([{"role": "user", "content": "hi"}], **kw)
    finally:
        await b.aclose()


def test_openrouter_request_shape_and_cost():
    sp = spec(max_tokens=4000, extra_body={"reasoning": {"effort": "low", "exclude": True}, "usage": {"extra": 1}})
    rec = Recorder([httpx.Response(200, json=ok_body(usage={"prompt_tokens": 12, "completion_tokens": 7, "cost": 0.0042,
                                                            "completion_tokens_details": {"reasoning_tokens": 3}}))])
    c = run(_complete(sp, rec))
    req = rec.requests[0]
    assert str(req.url) == "https://openrouter.ai/api/v1/chat/completions"
    assert req.headers["authorization"] == "Bearer sk-test"
    body = json.loads(req.content)
    assert body["model"] == "vendor/model" and body["temperature"] == 0.0 and body["max_tokens"] == 4000
    assert body["usage"] == {"include": True, "extra": 1}  # deep-merged extra_body
    assert body["reasoning"] == {"effort": "low", "exclude": True}
    assert c.text == "Hello there" and c.cost_usd == pytest.approx(0.0042) and c.cost_source == "reported"
    assert c.output_tokens == 7 and c.input_tokens == 12 and c.reasoning_tokens == 3
    assert c.finish_reason == "stop" and c.error is None and c.attempts == 1 and c.latency_s is not None


def test_max_tokens_call_override():
    rec = Recorder([httpx.Response(200, json=ok_body())])
    run(_complete(spec(), rec, max_tokens=99))
    assert json.loads(rec.requests[0].content)["max_tokens"] == 99


def test_ollama_and_openai_compat_urls():
    rec = Recorder([httpx.Response(200, json=ok_body())])
    run(_complete(spec(backend="ollama", model="qwen2.5:3b"), rec, api_key=None))
    assert str(rec.requests[0].url) == "http://localhost:11434/v1/chat/completions"
    assert "usage" not in json.loads(rec.requests[0].content)
    rec = Recorder([httpx.Response(200, json=ok_body())])
    run(_complete(spec(backend="openai_compat", base_url="http://gpu-box:8000/v1/"), rec, api_key=None))
    assert str(rec.requests[0].url) == "http://gpu-box:8000/v1/chat/completions"


def test_retries_on_429_and_5xx_with_backoff_and_retry_after():
    rec = Recorder([httpx.Response(429, headers={"retry-after": "7"}, text="slow down"),
                    httpx.Response(503, text="unavailable"),
                    httpx.Response(200, json=ok_body())])
    sleeps = []
    c = run(_complete(spec(), rec, sleeps))
    assert c.text == "Hello there" and c.attempts == 3
    assert sleeps[0] == 7.0  # Retry-After honoured
    assert 1.0 <= sleeps[1] <= 2.0  # base * 2**1 * jitter(0.5..1)


def test_retries_on_timeout_and_transport_errors():
    rec = Recorder([httpx.ReadTimeout("slow"), httpx.ConnectError("refused"), httpx.Response(200, json=ok_body())])
    c = run(_complete(spec(), rec))
    assert c.attempts == 3


def test_gives_up_after_max_retries():
    rec = Recorder([httpx.Response(500, text="boom")] * 4)
    with pytest.raises(BackendError) as e:
        run(_complete(spec(max_retries=3), rec))
    assert "HTTP 500" in str(e.value) and "after 4 attempt" in str(e.value)
    assert len(rec.requests) == 4


def test_no_retry_on_client_error():
    rec = Recorder([httpx.Response(400, text="bad model id")])
    with pytest.raises(BackendError) as e:
        run(_complete(spec(), rec))
    assert len(rec.requests) == 1 and "HTTP 400" in str(e.value)


def test_provider_error_in_200_body_is_retried():
    rec = Recorder([httpx.Response(200, json={"error": {"code": 502, "message": "upstream"}}),
                    httpx.Response(200, json=ok_body())])
    assert run(_complete(spec(), rec)).attempts == 2


def test_empty_content_with_reasoning_is_an_error_not_a_refusal():
    body = ok_body(content="")
    body["choices"][0]["message"]["reasoning"] = "Let me think about the scope..."
    body["choices"][0]["finish_reason"] = "length"
    c = run(_complete(spec(), Recorder([httpx.Response(200, json=body)])))
    assert c.error == "empty_content" and c.finish_reason == "length" and c.extra.get("has_reasoning")
    body = ok_body(content=None)
    assert run(_complete(spec(), Recorder([httpx.Response(200, json=body)]))).error == "empty_content"


def test_think_blocks_are_stripped():
    c = parse_chat_response(ok_body(content="<think>internal</think>\n\nFinal answer"), spec())
    assert c.text == "Final answer" and c.extra["think_stripped"]
    c = parse_chat_response(ok_body(content="<think>never closed, ran out of tokens"), spec())
    assert c.error == "empty_content"


def test_cost_fallback_from_prices():
    c = parse_chat_response(ok_body(), spec(price_in_per_mtok=1.0, price_out_per_mtok=10.0))
    assert c.cost_usd == pytest.approx((12 * 1 + 7 * 10) / 1e6) and c.cost_source == "estimated"


def test_budget_gate_blocks_before_sending():
    rec = Recorder([])
    with pytest.raises(BudgetExceeded):
        run(_complete(spec(), rec, gate=lambda: False))
    assert rec.requests == []


def test_openrouter_requires_key(tmp_path):
    cfg = Config(models=[], judges=[], concurrency={"openrouter": 2}, defaults={})
    with pytest.raises(BackendError, match="OPENROUTER_API_KEY"):
        make_backend(spec(), cfg, {}, dotenv_path=tmp_path / "missing.env")


def test_openrouter_key_from_dotenv(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# comment\nOPENROUTER_API_KEY='sk-from-dotenv'\n")
    cfg = Config(models=[], judges=[], concurrency={"openrouter": 2}, defaults={})

    async def go():
        b = make_backend(spec(), cfg, {}, dotenv_path=env)
        key = b.api_key
        await b.aclose()
        return key

    assert asyncio.run(go()) == "sk-from-dotenv"


def test_semaphores_shared_per_backend():
    cfg = Config(models=[], judges=[], concurrency={"ollama": 1}, defaults={})
    sems = {}

    async def go():
        a = make_backend(spec(key="a", backend="ollama"), cfg, sems)
        b = make_backend(spec(key="b", backend="ollama"), cfg, sems)
        c = make_backend(spec(key="c", backend="ollama", concurrency=3), cfg, sems)
        out = (a.sem is b.sem, a.sem is c.sem, c.sem._value)
        for x in (a, b, c):
            await x.aclose()
        return out

    assert asyncio.run(go()) == (True, False, 3)

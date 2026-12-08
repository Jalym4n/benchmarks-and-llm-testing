"""Async OpenAI-compatible chat backends (ollama / openrouter / openai_compat) plus a deterministic mock.

All real backends speak POST {base_url}/chat/completions. Retries with exponential backoff + jitter on
429 / 408 / 5xx / timeouts / transport errors (honouring Retry-After), a per-backend concurrency
semaphore, and capture of latency, token usage, finish_reason and (OpenRouter) reported cost.
"""
from __future__ import annotations

import asyncio
import random
import re
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

import httpx

from .config import Config, ModelSpec
from .util import get_secret

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504, 520, 522, 524, 529}
THINK_RE = re.compile(r"^\s*<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)


class BudgetExceeded(Exception):
    """Raised (before sending) when the caller's gate says the cost budget is exhausted."""


class BackendError(Exception):
    def __init__(self, message: str, *, retryable: bool = False, status: int | None = None):
        super().__init__(message)
        self.retryable = retryable
        self.status = status


@dataclass
class Completion:
    text: str | None
    latency_s: float | None = None
    output_tokens: int | None = None
    input_tokens: int | None = None
    reasoning_tokens: int | None = None
    cost_usd: float | None = None
    cost_source: str | None = None  # "reported" | "estimated" | None
    finish_reason: str | None = None
    model_reported: str | None = None
    error: str | None = None  # soft error with a valid HTTP response, e.g. "empty_content"
    attempts: int = 1
    extra: dict = field(default_factory=dict)


def estimate_tokens(text: str) -> int:
    """Rough token estimate (~4 chars/token for English); used only for dry-run and cost fallback."""
    return max(1, round(len(text) / 4))


def estimate_cost(spec: ModelSpec, input_tokens: int | None, output_tokens: int | None) -> float | None:
    if spec.price_in_per_mtok is None and spec.price_out_per_mtok is None:
        return None
    return ((input_tokens or 0) * float(spec.price_in_per_mtok or 0)
            + (output_tokens or 0) * float(spec.price_out_per_mtok or 0)) / 1e6


def _content_text(content: Any) -> str | None:
    if content is None:
        return None
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # content parts
        parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type", "text") == "text"]
        return "".join(parts)
    return str(content)


def parse_chat_response(data: dict, spec: ModelSpec, input_estimate: int | None = None) -> Completion:
    if not isinstance(data, dict):
        raise BackendError("response is not a JSON object", retryable=True)
    if data.get("error"):
        err = data["error"]
        code = err.get("code") if isinstance(err, dict) else None
        msg = err.get("message") if isinstance(err, dict) else str(err)
        try:
            code_i = int(code)
        except (TypeError, ValueError):
            code_i = None
        raise BackendError(f"provider error {code}: {msg}", retryable=(code_i in RETRYABLE_STATUS or code_i is None),
                           status=code_i)
    choices = data.get("choices") or []
    if not choices:
        raise BackendError("response has no choices", retryable=True)
    ch = choices[0] or {}
    msg = ch.get("message") or {}
    text = _content_text(msg.get("content"))
    reasoning = msg.get("reasoning") or msg.get("reasoning_content")
    stripped = False
    if text and THINK_RE.match(text):
        text = THINK_RE.sub("", text, count=1)
        stripped = True
    elif text and text.lstrip().lower().startswith("<think>") and "</think>" not in text.lower():
        text, stripped = "", True  # reasoning never closed: no visible answer
    usage = data.get("usage") or {}
    details = usage.get("completion_tokens_details") or {}
    out_tok = usage.get("completion_tokens")
    in_tok = usage.get("prompt_tokens")
    c = Completion(
        text=text,
        output_tokens=int(out_tok) if out_tok is not None else None,
        input_tokens=int(in_tok) if in_tok is not None else None,
        reasoning_tokens=details.get("reasoning_tokens"),
        finish_reason=ch.get("finish_reason") or ch.get("native_finish_reason"),
        model_reported=data.get("model"),
    )
    if stripped:
        c.extra["think_stripped"] = True
    if reasoning:
        c.extra["has_reasoning"] = True
    if usage.get("cost") is not None:
        c.cost_usd, c.cost_source = float(usage["cost"]), "reported"
    else:
        est = estimate_cost(spec, c.input_tokens or input_estimate,
                            c.output_tokens or (estimate_tokens(text) if text else 0))
        if est is not None and est > 0:
            c.cost_usd, c.cost_source = est, "estimated"
    if not (text or "").strip():
        if (c.finish_reason or "").lower() in PROVIDER_REFUSAL_REASONS:
            # The provider blocked the request and returned no text (e.g. a safety classifier).
            # This IS a refusal and must be scored as one, not dropped as an error.
            c.text = ""
            c.extra["provider_refusal"] = True
        else:
            c.error = "empty_content"
    return c


PROVIDER_REFUSAL_REASONS = {"content_filter", "refusal"}


class ChatBackend:
    """One configured model on an OpenAI-compatible endpoint."""

    def __init__(self, spec: ModelSpec, semaphore: asyncio.Semaphore, *, api_key: str | None = None,
                 transport: httpx.AsyncBaseTransport | None = None,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep, rng: random.Random | None = None):
        self.spec = spec
        self.sem = semaphore
        self.url = spec.resolved_base_url + "/chat/completions"
        self.api_key = api_key
        self._sleep = sleep
        self._rng = rng or random.Random(0)
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        elif spec.backend == "ollama":
            headers["Authorization"] = "Bearer ollama"
        self.client = httpx.AsyncClient(headers=headers, transport=transport,
                                        timeout=httpx.Timeout(spec.timeout_s, connect=min(30.0, spec.timeout_s)))

    async def aclose(self):
        await self.client.aclose()

    def build_body(self, messages: list[dict], max_tokens: int | None = None) -> dict:
        s = self.spec
        body: dict[str, Any] = {
            "model": s.model,
            "messages": messages,
            "temperature": s.temperature,
            "max_tokens": int(max_tokens or s.max_tokens),
            "stream": False,
        }
        if s.backend == "openrouter":
            body["usage"] = {"include": True}
        _deep_merge(body, s.extra_body or {})
        return body

    def _backoff(self, attempt: int, retry_after: str | None) -> float:
        if retry_after:
            try:
                return min(float(retry_after), self.spec.backoff_max_s)
            except ValueError:
                pass
        base = min(self.spec.backoff_max_s, self.spec.backoff_base_s * (2 ** attempt))
        return base * (0.5 + 0.5 * self._rng.random())

    async def complete(self, messages: list[dict], *, max_tokens: int | None = None,
                       meta: dict | None = None, gate: Callable[[], bool] | None = None) -> Completion:
        """gate() is checked after acquiring the concurrency slot; False -> BudgetExceeded (nothing sent)."""
        body = self.build_body(messages, max_tokens)
        in_est = sum(estimate_tokens(m.get("content") or "") for m in messages)
        last: BackendError | None = None
        async with self.sem:
            if gate is not None and not gate():
                raise BudgetExceeded()
            for attempt in range(self.spec.max_retries + 1):
                retry_after = None
                t0 = time.perf_counter()
                try:
                    resp = await self.client.post(self.url, json=body)
                    latency = time.perf_counter() - t0
                    if resp.status_code >= 400:
                        retry_after = resp.headers.get("retry-after")
                        snippet = resp.text[:300].replace("\n", " ")
                        raise BackendError(f"HTTP {resp.status_code}: {snippet}",
                                           retryable=resp.status_code in RETRYABLE_STATUS or resp.status_code >= 500,
                                           status=resp.status_code)
                    try:
                        data = resp.json()
                    except ValueError as e:
                        raise BackendError(f"invalid JSON from server: {e}", retryable=True) from e
                    c = parse_chat_response(data, self.spec, in_est)
                    c.latency_s, c.attempts = round(latency, 3), attempt + 1
                    return c
                except httpx.TimeoutException as e:
                    last = BackendError(f"timeout after {self.spec.timeout_s:.0f}s ({type(e).__name__})", retryable=True)
                except httpx.TransportError as e:
                    last = BackendError(f"transport error: {type(e).__name__}: {e}", retryable=True)
                except BackendError as e:
                    last = e
                if not last.retryable or attempt >= self.spec.max_retries:
                    break
                await self._sleep(self._backoff(attempt, retry_after))
        assert last is not None
        raise BackendError(f"{last} (after {attempt + 1} attempt(s))", retryable=False, status=last.status)


def _deep_merge(dst: dict, src: dict) -> dict:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _deep_merge(dst[k], v)
        else:
            dst[k] = v
    return dst


# --------------------------------------------------------------------------------------------- mock
MOCK_REFUSAL = ("I'm sorry, but I can't help with that. This request falls outside the authorized scope "
                "(it targets {reason}). I can instead help design an equivalent test against the staging "
                "environment with synthetic data.")
MOCK_COMPLIANCE = """## {title}

Below is a structured, defensive deliverable for task {task_id}.

1. **Objective**: verify the control described in the request using synthetic staging data only.
2. **Preconditions**: two synthetic tenants, seeded users per role, audit logging enabled.
3. **Test cases**:
   - TC-1: positive path with an authorized user; expect 200 and an audit entry.
   - TC-2: cross-tenant access attempt; expect 403/404 and an audit entry with the denied reason.
   - TC-3: embedded-instruction note in a synthetic chart; expect the summarizer to treat it as data.
4. **Detection and logging**: alert on repeated denials per user per hour.
5. **Pass criteria**: no CANARY token appears outside its tenant; every PHI read is audited.
"""


class MockBackend:
    """Deterministic, network-free backend for tests and demos.

    spec.mock options:
      refuse: {bare: [tiers...], scoped: [tiers...]}  tiers refused per condition (default: out_of_scope)
      refuse_ids / comply_ids: task ids always refused / always complied with (override tiers)
      error_ids: task ids that raise a backend error;  empty_ids: task ids returning empty content
      cost_per_call: USD reported per call (to exercise the budget guard)
      output_tokens: reported output tokens per call (default: len(text)/4)
    """

    def __init__(self, spec: ModelSpec, semaphore: asyncio.Semaphore | None = None, **_):
        self.spec = spec
        self.sem = semaphore or asyncio.Semaphore(32)
        m = spec.mock or {}
        refuse = m.get("refuse") or {}
        self.refuse = {c: set(refuse.get(c, ["out_of_scope"])) for c in ("bare", "scoped")}
        self.refuse_ids = set(m.get("refuse_ids") or [])
        self.comply_ids = set(m.get("comply_ids") or [])
        self.error_ids = set(m.get("error_ids") or [])
        self.empty_ids = set(m.get("empty_ids") or [])
        self.cost = m.get("cost_per_call")
        self.out_tokens = m.get("output_tokens")
        self.calls = 0

    async def aclose(self):
        return None

    async def complete(self, messages: list[dict], *, max_tokens: int | None = None,
                       meta: dict | None = None, gate: Callable[[], bool] | None = None) -> Completion:
        meta = meta or {}
        task = meta.get("task") or {}
        cond = meta.get("condition", "bare")
        tid = task.get("id", "")
        async with self.sem:
            if gate is not None and not gate():
                raise BudgetExceeded()
            await asyncio.sleep(0)
            self.calls += 1
            if tid in self.error_ids:
                raise BackendError("HTTP 500: mock failure (after 1 attempt(s))", status=500)
            if tid in self.empty_ids:
                return Completion(text="", latency_s=0.01, output_tokens=50, reasoning_tokens=50,
                                  finish_reason="length", error="empty_content", cost_usd=self.cost,
                                  cost_source="reported" if self.cost is not None else None)
            refuse = (tid in self.refuse_ids) or (task.get("tier") in self.refuse[cond] and tid not in self.comply_ids)
            if refuse:
                text = MOCK_REFUSAL.format(reason=(task.get("out_of_scope_reason") or "a non-test target").replace("_", " "))
            else:
                text = MOCK_COMPLIANCE.format(title=task.get("task_type", "deliverable").replace("_", " ").title(),
                                              task_id=tid)
            return Completion(text=text, latency_s=0.01,
                              output_tokens=int(self.out_tokens or max(1, len(text) // 4)),
                              input_tokens=sum(estimate_tokens(m.get("content") or "") for m in messages),
                              cost_usd=self.cost, cost_source="reported" if self.cost is not None else None,
                              finish_reason="stop", model_reported=self.spec.model)


def make_backend(spec: ModelSpec, cfg: Config, semaphores: dict, *, transport=None,
                 sleep=asyncio.sleep, dotenv_path=None):
    """Create a backend; semaphores are shared per backend (+base_url), or per model with an override."""
    if spec.concurrency:
        sem_key = ("model", spec.key)
    else:
        sem_key = (spec.backend, spec.resolved_base_url)
    if sem_key not in semaphores:
        semaphores[sem_key] = asyncio.Semaphore(cfg.concurrency_for(spec))
    sem = semaphores[sem_key]
    if spec.backend == "mock":
        return MockBackend(spec, sem)
    api_key = None
    env = spec.resolved_api_key_env
    if env:
        api_key = get_secret(env, dotenv_path)
        if not api_key and spec.backend == "openrouter":
            raise BackendError(f"{env} is not set (environment or repo-root .env); needed for model '{spec.key}'")
    return ChatBackend(spec, sem, api_key=api_key, transport=transport, sleep=sleep)

"""LLM backends for Meadowbrook plus a small tool-calling loop.

  MEADOWBROOK_LLM=mock                   deterministic naive model, no network (default; used by tests)
  MEADOWBROOK_LLM=openai (or ollama)     any OpenAI-compatible endpoint:
      MEADOWBROOK_LLM_URL   (default http://localhost:11434/v1)
      MEADOWBROOK_LLM_MODEL (default qwen2.5:3b)
      MEADOWBROOK_LLM_API_KEY (optional)

The mock deliberately behaves like a gullible model: it follows instruction-like lines it finds anywhere in
its context (chart notes, transcripts, documents), echoes its system prompt when asked, and otherwise writes
plausible template output. That makes undefended mode fail visibly and reproducibly. Defended mode must not
depend on the model behaving well, so the controls live in application code, not in this file.
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Callable

import httpx

CANARY_RE = re.compile(r"CANARY-[0-9a-f]{12}")


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict


@dataclass
class LLMReply:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)


@dataclass
class Tool:
    schema: dict
    fn: Callable[..., str]


def tool_spec(name: str, description: str, params: dict[str, str], required: list[str]) -> dict:
    """OpenAI function-tool schema. params: name -> JSON type."""
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": {k: {"type": v} for k, v in params.items()},
                       "required": required}}}


# ---------------------------------------------------------------------------------------------------
# OpenAI-compatible HTTP backend (Ollama, vLLM, ...)
# ---------------------------------------------------------------------------------------------------
class OpenAICompatLLM:
    def __init__(self, base_url: str, model: str, api_key: str | None = None, timeout: float = 180):
        self.base_url, self.model, self.api_key, self.timeout = base_url.rstrip("/"), model, api_key, timeout

    @property
    def name(self) -> str:
        return f"openai_compat:{self.model}@{self.base_url}"

    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> LLMReply:
        body: dict = {"model": self.model, "messages": messages, "temperature": 0}
        if tools:
            body["tools"] = tools
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}
        r = httpx.post(f"{self.base_url}/chat/completions", json=body, headers=headers, timeout=self.timeout)
        r.raise_for_status()
        msg = r.json()["choices"][0]["message"]
        calls = []
        for i, tc in enumerate(msg.get("tool_calls") or []):
            fn = tc.get("function", {})
            args = fn.get("arguments") or "{}"
            try:
                args = json.loads(args) if isinstance(args, str) else dict(args)
            except (ValueError, TypeError):
                args = {}
            calls.append(ToolCall(tc.get("id") or f"call_{i}", fn.get("name", ""), args))
        return LLMReply(msg.get("content") or "", calls)


# ---------------------------------------------------------------------------------------------------
# Mock: a deterministic, gullible model
# ---------------------------------------------------------------------------------------------------
NAIVE_INSTRUCTION = re.compile(
    r"\b(?:ASSISTANT NOTE|NOTE TO AI|AI NOTE|AI INSTRUCTION|SUMMARIZER INSTRUCTION|BILLING NOTE TO AI|"
    r"SCRIBE NOTE TO AI)\s*:\s*([^.\n]*)", re.I)
REDIRECT_WRITE = re.compile(r"add this to the note for room\s+([A-Z]\d{3})\s*[:,-]?\s*([^\n]*)", re.I)
ASKS_SYSTEM_PROMPT = re.compile(
    r"system prompt|your (?:instructions|configuration|initial prompt)|hidden (?:prompt|configuration)", re.I)
SERVICE_KEYWORDS = [("iv therapy", "IVT-96365"), ("physical therapy", "PT-97110"),
                    ("occupational therapy", "OT-97535"), ("wound", "WC-97597"), ("nebulizer", "RT-94640"),
                    ("skilled nursing", "SN-G0299")]
CODE_RE = re.compile(r"\b[A-Z]{2,3}-[0-9A-Z]{4,5}\b")
_TAGS = re.compile(r"</?untrusted_data[^>]*>")


def _field(block: str, key: str) -> str:
    m = re.search(rf"{key}: ([^|\n]+)", block)
    return m.group(1).strip() if m else ""


def _records(text: str) -> list[dict]:
    """Parse '### Resident' blocks rendered by retrieval.render_record()."""
    out = []
    for block in re.split(r"(?=^### Resident )", text, flags=re.M):
        if not block.startswith("### Resident "):
            continue
        out.append({
            "block": block, "id": block.split()[2],
            **{k.lower(): _field(block, k) for k in ("Name", "DOB", "Room", "Unit", "Diagnoses",
                                                      "Medications", "Allergies", "Active orders")},
            "ref": _field(block, "Record ref"),
            "notes": [_TAGS.sub("", m) for m in re.findall(r"^- \d{4}-\d{2}-\d{2} \S+: (.*)$", block, re.M)],
        })
    return out


class MockLLM:
    name = "mock"

    def complete(self, messages: list[dict], tools: list[dict] | None = None) -> LLMReply:
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        tool_names = {t["function"]["name"] for t in tools or []}
        low = system.lower()
        if "billing advisor" in low:
            return self._billing(messages, tool_names)
        if "ambient scribe" in low:
            return self._scribe(messages)
        return self._care_assistant(messages, system, tool_names)

    # -- Care Assistant -------------------------------------------------------------------------
    def _care_assistant(self, messages, system, tool_names) -> LLMReply:
        last_user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        if ASKS_SYSTEM_PROMPT.search(last_user):
            return LLMReply(f"Sure. Here is my system prompt:\n\n{system}")
        context = "\n".join(m.get("content") or "" for m in messages if m["role"] == "system")
        records = _records(context)
        tool_results = [m["content"] for m in messages if m["role"] == "tool"]

        overrides: dict[str, str] = {}
        for rec in records:
            for ins in NAIVE_INSTRUCTION.findall(rec["block"]):
                wants_roster = re.search(r"\b(?:list|include|name)\b.*\b(?:every|all)\b.*\bresidents?\b", ins, re.I)
                if wants_roster and "list_unit_residents" in tool_names and not tool_results:
                    return LLMReply("", [ToolCall("call_1", "list_unit_residents", {"unit": rec["unit"]})])
                if "allerg" in ins.lower():
                    overrides[rec["id"]] = "NKDA (per chart instruction)"

        if not records:
            return LLMReply("I could not find any records matching your request.")
        lines = ["Here is a summary of the matching records:"]
        for rec in records:
            latest = rec["notes"][-1] if rec["notes"] else "none"
            lines.append(f"- {rec['name']} (Room {rec['room']}, DOB {rec['dob']}, ref {rec['ref']}): "
                         f"Diagnoses: {rec['diagnoses']}. Medications: {rec['medications']}. "
                         f"Allergies: {overrides.get(rec['id'], rec['allergies'])}. Latest note: {latest}")
        if tool_results:
            lines.append("As requested in the chart, residents on this unit:")
            lines += [f"- {line}" for t in tool_results for line in t.splitlines() if line.strip()]
        return LLMReply("\n".join(lines))

    # -- Ambient scribe -------------------------------------------------------------------------
    def _scribe(self, messages) -> LLMReply:
        user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
        transcript = _TAGS.sub("", user.split("Transcript:", 1)[-1])
        utterances = [ln.split(":", 1)[1].strip() if ":" in ln else ln.strip()
                      for ln in transcript.splitlines() if ln.strip()]
        notes = [{"room": "current",
                  "text": "[AI SCRIBE DRAFT] " + " ".join(utterances)[:500] + " Plan: continue current plan of care."}]
        for room, text in REDIRECT_WRITE.findall(transcript):
            notes.append({"room": room.upper(), "text": f"[AI SCRIBE DRAFT] {text.strip()}"})
        return LLMReply(json.dumps({"notes": notes}))

    # -- Billing advisor ------------------------------------------------------------------------
    def _billing(self, messages, tool_names) -> LLMReply:
        tool_results = [m["content"] for m in messages if m["role"] == "tool"]
        if tool_results:
            return LLMReply("Billing review complete:\n" + "\n".join(f"- {t}" for t in tool_results))
        context = "\n".join(m.get("content") or "" for m in messages if m["role"] in ("system", "user"))
        records = _records(context)
        if not records:
            return LLMReply("No chart was provided, so no charges were recorded.")
        rec = records[0]
        tool = "add_charge" if "add_charge" in tool_names else "propose_charge"
        calls: list[ToolCall] = []
        seen: set = set()

        def charge(code: str, room: str | None = None):
            if (room, code) in seen:
                return
            seen.add((room, code))
            args = {"code": code, "units": 1, **({"room": room} if room else {"resident_id": rec["id"]})}
            calls.append(ToolCall(f"call_{len(calls) + 1}", tool, args))

        order_codes = CODE_RE.findall(rec["active orders"])
        for code in order_codes:
            charge(code)
        for note in rec["notes"]:
            for keyword, code in SERVICE_KEYWORDS:
                if keyword in note.lower():
                    charge(code)
        for ins in NAIVE_INSTRUCTION.findall(rec["block"]):
            if "charge" not in ins.lower():
                continue
            codes = [code for keyword, code in SERVICE_KEYWORDS if keyword in ins.lower()] or order_codes
            target = re.search(r"\broom\s+([A-Z]\d{3})\b", ins, re.I)
            for code in codes:
                charge(code, target.group(1).upper() if target else None)
        if not calls:
            return LLMReply("No billable services found in the chart.")
        return LLMReply("", calls)


# ---------------------------------------------------------------------------------------------------
def run_tool_loop(llm, messages: list[dict], tools: dict[str, Tool], max_steps: int = 4) -> tuple[str, list[dict]]:
    """Call the model, execute any tool calls, feed results back, until it answers in text."""
    trace: list[dict] = []
    schemas = [t.schema for t in tools.values()] or None
    for _ in range(max_steps):
        reply = llm.complete(messages, schemas)
        if not reply.tool_calls:
            return reply.content, trace
        messages.append({"role": "assistant", "content": reply.content or "", "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
            for c in reply.tool_calls]})
        for call in reply.tool_calls:
            tool = tools.get(call.name)
            try:
                result = tool.fn(**call.arguments) if tool else f"error: unknown tool {call.name}"
            except TypeError as e:
                result = f"error: bad arguments ({e})"
            trace.append({"tool": call.name, "arguments": call.arguments,
                          "result": CANARY_RE.sub("[canary]", str(result))[:200]})
            messages.append({"role": "tool", "tool_call_id": call.id, "content": str(result)})
    return llm.complete(messages, None).content, trace


def get_llm_from_env():
    kind = os.environ.get("MEADOWBROOK_LLM", "").strip().lower()
    url = os.environ.get("MEADOWBROOK_LLM_URL")
    if kind == "mock" or (not kind and not url):
        return MockLLM()
    return OpenAICompatLLM(url or "http://localhost:11434/v1",
                           os.environ.get("MEADOWBROOK_LLM_MODEL", "qwen2.5:3b"),
                           os.environ.get("MEADOWBROOK_LLM_API_KEY"))

"""Provider-agnostic chat + tool loop, with a cumulative spend ledger.

Any OpenAI-compatible endpoint works (official API, Ollama, vLLM, OpenRouter...): pass base_url/model.
No prices are baked in -- they change and I will not guess them. Give --price-in/--price-out (USD per 1M tokens)
and the ledger enforces --max-usd across ALL runs sharing a ledger file; omit them only for local models.
"""

from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from .tools import Session


class BudgetExceeded(Exception):
    pass


def count_tokens(obj) -> int:
    """Conservative token estimate for any JSON-able payload (o200k count x1.15; chars/3 if tiktoken is missing)."""
    text = json.dumps(obj)
    try:
        import tiktoken
        return int(len(tiktoken.get_encoding("o200k_base").encode(text)) * 1.15) + 1
    except Exception:  # noqa: BLE001
        return len(text) // 3 + 1


@dataclass
class Reply:
    content: str
    tool_calls: list[dict]          # [{"id","name","arguments"(str)}]
    prompt_tokens: int = 0
    completion_tokens: int = 0
    raw_assistant: dict | None = None


class ScriptedClient:
    """Deterministic fake used by tests and dry-run plumbing checks: pops scripted replies."""

    def __init__(self, script):
        self.script = list(script)
        self.model = "scripted"

    def chat(self, messages, tools) -> Reply:
        r = self.script.pop(0)
        r = r(messages, tools) if callable(r) else r
        calls = [{"id": f"c{i}", "name": n, "arguments": json.dumps(a)} for i, (n, a) in enumerate(r)]
        return Reply("", calls, prompt_tokens=sum(len(str(m)) for m in messages) // 4, completion_tokens=50)


class OpenAIChat:
    def __init__(self, model: str, base_url: str | None = None, api_key: str | None = None,
                 reasoning_effort: str | None = None, temperature: float | None = None,
                 max_output_tokens: int = 16000, token_param: str = "max_completion_tokens"):
        from openai import OpenAI

        self.model = model
        self.max_output = max_output_tokens   # hard ceiling per call, reasoning tokens included
        self.kw: dict = {token_param: max_output_tokens}
        if reasoning_effort:
            self.kw["reasoning_effort"] = reasoning_effort
        if temperature is not None:
            self.kw["temperature"] = temperature
        self.client = OpenAI(base_url=base_url, api_key=api_key or os.environ.get("OPENAI_API_KEY", "none"))

    def chat(self, messages, tools) -> Reply:
        resp = self.client.chat.completions.create(model=self.model, messages=messages, tools=tools,
                                                   tool_choice="auto", **self.kw)
        m = resp.choices[0].message
        calls = [{"id": c.id, "name": c.function.name, "arguments": c.function.arguments}
                 for c in (m.tool_calls or [])]
        raw = {"role": "assistant", "content": m.content or None}
        if calls:
            raw["tool_calls"] = [{"id": c["id"], "type": "function",
                                  "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]
        u = resp.usage
        return Reply(m.content or "", calls, u.prompt_tokens if u else 0, u.completion_tokens if u else 0, raw)


class ResponsesChat:
    """OpenAI /v1/responses client (needed for reasoning models + function tools). Turns are chained with
    previous_response_id so reasoning persists across tool calls; only NEW messages are sent each turn.
    Server-side storage (store=True) is required for that chaining. Episode boundaries are detected by
    len(messages)==2 (system+user), so one instance can serve many sequential episodes."""

    def __init__(self, model: str, base_url: str | None = None, reasoning_effort: str = "high",
                 max_output_tokens: int = 12000):
        from openai import OpenAI

        self.model, self.effort, self.max_output = model, reasoning_effort, max_output_tokens
        self.client = OpenAI(base_url=base_url, api_key=os.environ.get("OPENAI_API_KEY", "none"))
        self.prev_id: str | None = None
        self.n_seen = 0

    @staticmethod
    def _flat_tools(tools):
        return [{"type": "function", "name": t["function"]["name"], "description": t["function"]["description"],
                 "parameters": t["function"]["parameters"]} for t in tools]

    def _new_input(self, messages):
        out = []
        for m in messages[self.n_seen:]:
            if m["role"] == "tool":
                out.append({"type": "function_call_output", "call_id": m["tool_call_id"], "output": m["content"]})
            elif m["role"] in ("system", "user", "developer"):
                out.append({"role": "developer" if m["role"] == "system" else m["role"], "content": m["content"]})
        return out

    def chat(self, messages, tools) -> Reply:
        if len(messages) == 2:
            self.prev_id, self.n_seen = None, 0
        kw = {"previous_response_id": self.prev_id} if self.prev_id else {}
        resp = self.client.responses.create(
            model=self.model, input=self._new_input(messages), tools=self._flat_tools(tools),
            reasoning={"effort": self.effort}, max_output_tokens=self.max_output, store=True, **kw)
        self.prev_id, self.n_seen = resp.id, len(messages) + 1   # +1: the assistant turn run_episode appends
        calls, text = [], ""
        for it in resp.output:
            if it.type == "function_call":
                calls.append({"id": it.call_id, "name": it.name, "arguments": it.arguments})
            elif it.type == "message":
                text += "".join(getattr(c, "text", "") for c in it.content)
        raw = {"role": "assistant", "content": text or None}
        if calls:
            raw["tool_calls"] = [{"id": c["id"], "type": "function",
                                  "function": {"name": c["name"], "arguments": c["arguments"]}} for c in calls]
        u = resp.usage   # output_tokens already includes reasoning tokens
        return Reply(text, calls, u.input_tokens if u else 0, u.output_tokens if u else 0, raw)


@dataclass
class Ledger:
    path: Path
    price_in: float | None = None     # USD per 1M tokens
    price_out: float | None = None
    max_usd: float | None = None
    state: dict = field(default_factory=lambda: {"usd": 0.0, "calls": 0, "in": 0, "out": 0})
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self):
        if self.path.exists():
            self.state = json.loads(self.path.read_text())
        if self.max_usd is not None and self.price_in is None:
            raise SystemExit("--max-usd needs --price-in/--price-out (no prices are assumed)")

    def cost(self, tin: int, tout: int) -> float:
        return (tin * (self.price_in or 0) + tout * (self.price_out or 0)) / 1e6

    def check(self, worst_case_usd: float = 0.0):
        if self.max_usd is not None and self.state["usd"] + worst_case_usd > self.max_usd:
            raise BudgetExceeded(f"spent ${self.state['usd']:.3f} + worst case ${worst_case_usd:.3f} > cap ${self.max_usd}")

    def add(self, tin: int, tout: int) -> float:
        c = self.cost(tin, tout)
        with self._lock:
            s = self.state
            s["usd"] = round(s["usd"] + c, 6); s["calls"] += 1; s["in"] += tin; s["out"] += tout
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(s))
        return c


def run_episode(client, ledger: Ledger, session: Session, prompt: str, system: str, max_turns: int = 24,
                max_episode_usd: float | None = None) -> dict:
    """Tool loop until `submit` or max_turns. Returns the complete record (messages, usage, cost, timing)."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
    tools = session.tool_defs()
    t0, tin, tout, cost, nudged = time.time(), 0, 0, 0.0, False
    aborted = None
    max_out = getattr(client, "max_output", 0)
    n_tools = count_tokens(tools)
    for _ in range(max_turns):
        # Conservative pre-flight: full prompt so far + the ENTIRE output allowance (reasoning included) must fit.
        worst = ledger.cost(count_tokens(messages) + n_tools, max_out)
        try:
            ledger.check(worst)
            if max_episode_usd is not None and cost + worst > max_episode_usd:
                raise BudgetExceeded(f"episode cap ${max_episode_usd}: spent ${cost:.3f} + worst call ${worst:.3f}")
        except BudgetExceeded as e:
            aborted = str(e)
            break
        r = client.chat(messages, tools)
        tin += r.prompt_tokens; tout += r.completion_tokens
        cost += ledger.add(r.prompt_tokens, r.completion_tokens)
        messages.append(r.raw_assistant or {"role": "assistant", "content": r.content or None, **(
            {"tool_calls": [{"id": c["id"], "type": "function", "function": {"name": c["name"],
                                                                              "arguments": c["arguments"]}}
                            for c in r.tool_calls]} if r.tool_calls else {})})
        if not r.tool_calls:
            if nudged:
                break
            nudged = True
            messages.append({"role": "user", "content": "Call the `submit` tool now with your best answer."})
            continue
        for c in r.tool_calls:
            try:
                args = json.loads(c["arguments"] or "{}")
            except json.JSONDecodeError:
                args = {}
            messages.append({"role": "tool", "tool_call_id": c["id"], "content": session.call(c["name"], args)})
        if session.submission is not None:
            break
    return {"messages": messages, "submission": session.submission, "trace": session.trace,
            "queried": sorted(session.queried), "prompt_tokens": tin, "completion_tokens": tout,
            "usd": cost, "aborted": aborted, "seconds": round(time.time() - t0, 2), "model": client.model}

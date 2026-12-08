"""LLM backends + spend control. OpenAIBackend uses the Responses API (tool calling for gpt-6-astra requires it), chained with
previous_response_id. It is only constructible with allow_real_api=True -- nothing in this repo sets that implicitly.
MockBackend never imports openai and never touches the network."""
import json, os, time, pathlib
from dataclasses import dataclass, field

class BudgetExceeded(Exception): pass
class BackendError(Exception): pass

@dataclass
class ToolCall: call_id: str; name: str; arguments: str
@dataclass
class LLMResponse:
    tool_calls: list; text: str = ""; usage: dict = field(default_factory=dict); cost: float = 0.0
    response_id: str | None = None; status: str = "completed"; incomplete_reason: str | None = None

def est_tokens(obj):                      # deliberately pessimistic: ~3 chars/token
    return len(obj if isinstance(obj, str) else json.dumps(obj, default=str)) // 3 + 1

class Ledger:
    """Persistent cross-run spend ledger (global cap)."""
    def __init__(self, path, cap):
        self.path, self.cap = pathlib.Path(path), cap
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {"usd": 0.0, "calls": 0, "in": 0, "out": 0}
    def check(self, extra=0.0):
        if self.state["usd"] + extra > self.cap: raise BudgetExceeded(f"global cap ${self.cap}: spent ${self.state['usd']:.3f} + next call est ${extra:.3f}")
    def add(self, cost, tin, tout):
        s = self.state; s["usd"] = round(s["usd"] + cost, 6); s["calls"] += 1; s["in"] += tin; s["out"] += tout
        self.path.parent.mkdir(parents=True, exist_ok=True); self.path.write_text(json.dumps(s))

class Budget:
    def __init__(self, cfg, ledger=None):
        self.pr, self.b, self.l, self.ledger = cfg["pricing_usd_per_1m"], cfg["budget"], cfg["llm"], ledger
        self.spent = 0.0; self.calls = 0; self.tin = self.tcached = self.tout = self.treason = 0
    def price(self, tin, tcached, tout):
        return ((tin - tcached) * self.pr["input"] + tcached * self.pr["cached_input"] + tout * self.pr["output"]) / 1e6
    def precheck(self, ctx_tokens):
        """Pessimistic: whole context at uncached input price + expected_output_tokens at output price (the hard per-call
        ceiling max_output_tokens may exceed this by at most one call's worth; global/session spend is re-checked after every call)."""
        if self.calls >= self.l["max_turns"]: raise BudgetExceeded(f"max_turns {self.l['max_turns']} reached")
        est = self.price(ctx_tokens, 0, min(self.b["expected_output_tokens"], self.l["max_output_tokens"]))
        if self.spent + est > self.b["max_session_usd"]: raise BudgetExceeded(f"session cap ${self.b['max_session_usd']}: spent ${self.spent:.3f} + est ${est:.3f}")
        if self.ledger: self.ledger.check(est)
    def record(self, usage):
        c = self.price(usage["input"], usage["cached"], usage["output"]); self.spent += c; self.calls += 1
        self.tin += usage["input"]; self.tcached += usage["cached"]; self.tout += usage["output"]; self.treason += usage["reasoning"]
        if self.ledger: self.ledger.add(c, usage["input"], usage["output"])
        return c
    def summary(self):
        return {"calls": self.calls, "input_tokens": self.tin, "cached_input_tokens": self.tcached, "output_tokens": self.tout,
                "reasoning_tokens": self.treason, "cost_usd": round(self.spent, 5)}

class OpenAIBackend:
    name = "openai"
    def __init__(self, cfg, budget, allow_real_api=False, event_log=None):
        if not allow_real_api: raise BackendError("real API disabled: pass allow_real_api=True (CLI: --allow-real-api)")
        if not os.environ.get("OPENAI_API_KEY"): raise BackendError("OPENAI_API_KEY not set")
        from openai import OpenAI
        l = cfg["llm"]; self.model, self.effort, self.max_out, self.store = l["model"], l["reasoning_effort"], l["max_output_tokens"], l.get("store", True)
        self.retries, self.backoff = l["max_retries"], l["backoff_seconds"]; self.budget, self.event_log = budget, event_log
        self.base_url = l.get("base_url", "https://api.openai.com/v1")
        self.client = OpenAI(base_url=self.base_url); self.prev_id = None; self.ctx = 0   # explicit: never inherit OPENAI_BASE_URL
    def send(self, instructions, items, tools):
        import openai
        self.ctx += est_tokens(items) + (est_tokens(tools) + est_tokens(instructions) if self.prev_id is None else 0)
        self.budget.precheck(self.ctx)
        kw = dict(model=self.model, instructions=instructions, input=items, reasoning={"effort": self.effort}, max_output_tokens=self.max_out, store=self.store)
        if tools: kw.update(tools=tools, parallel_tool_calls=False)         # an empty tool list means a genuinely tool-free request: no `tools` field at all
        if self.prev_id: kw["previous_response_id"] = self.prev_id
        for attempt in range(self.retries + 1):
            try: r = self.client.responses.create(**kw); break
            except (openai.RateLimitError, openai.APIConnectionError, openai.APITimeoutError, openai.InternalServerError) as e:
                if attempt == self.retries: raise BackendError(f"API failed after {attempt+1} attempts: {type(e).__name__}")
                time.sleep(self.backoff[min(attempt, len(self.backoff) - 1)])
            except (openai.NotFoundError, openai.BadRequestError, openai.PermissionDeniedError, openai.AuthenticationError) as e:
                raise BackendError(f"{type(e).__name__} for model {self.model!r}: {str(e)[:300]}. Not substituting another model; set llm.model in configs/llm_experiment.yaml.")
        self.prev_id = r.id
        u = r.usage; d_in = getattr(u, "input_tokens_details", None); d_out = getattr(u, "output_tokens_details", None)
        usage = {"input": u.input_tokens, "cached": getattr(d_in, "cached_tokens", 0) or 0, "output": u.output_tokens, "reasoning": getattr(d_out, "reasoning_tokens", 0) or 0}
        cost = self.budget.record(usage)
        calls = [ToolCall(it.call_id, it.name, it.arguments) for it in r.output if it.type == "function_call"]
        text = "".join(getattr(c, "text", "") for it in r.output if it.type == "message" for c in it.content)
        self.ctx += usage["output"]
        return LLMResponse(calls, text, usage, cost, r.id, r.status, getattr(getattr(r, "incomplete_details", None), "reason", None))

class MockBackend:
    """Deterministic scripted 'LLM' producing VALID patches from the tool outputs it receives. For plumbing tests only."""
    name = "mock"
    def __init__(self, mode, seed=0):
        import random
        self.mode, self.rng, self.step, self.names, self.out, self.n = mode, random.Random(seed), 0, {}, {}, 0
    def _tc(self, name, args):
        self.n += 1; cid = f"mock{self.n}"; self.names[cid] = name
        return ToolCall(cid, name, json.dumps(args))
    def _absorb(self, items):
        for it in items:
            if isinstance(it, dict) and it.get("type") == "function_call_output":
                try: self.out[self.names[it["call_id"]]] = json.loads(it["output"])
                except Exception: pass
    def _patch(self, scale, extra=False):
        fl = self.out.get("inspect_failures", {}); ch = [c["channel"] for c in fl.get("activation_shift_clean_vs_adv", {}).get("conv3", {}).get("top_channels_by_relative_shift", [])][:3] or [0, 1, 2]
        ops = [{"op": "scale", "param": "conv3.weight", "index": [c, "all", "all", "all"], "factor": scale} for c in ch]
        if extra: ops.append({"op": "low_rank", "param": "fc.weight", "rows": [0, 1], "cols": [0, 1, 2], "u": [[0.01], [-0.01]], "v": [[1.0, 0.5, -0.5]]})
        return {"description": f"mock: attenuate conv3 filters {ch} by {scale}", "ops": ops}
    def send(self, instructions, items, tools):
        self._absorb(items); s = self.step; self.step += 1; U = LLMResponse
        usage = {"input": 0, "cached": 0, "output": 0, "reasoning": 0}
        if self.mode == "oneshot":
            plan = [[("inspect_model", {})], [("inspect_failures", {}), ("inspect_weights", {"param": "conv3.weight", "index": [0, "all", "all", "all"]})],
                    [("edit_weights", {"patch": self._patch(0.9, True)})]]
        elif self.mode == "interpret":
            plan = [[("inspect_model", {})], [("inspect_failures", {})], None]
            if s == 2:
                fl = self.out.get("inspect_failures", {}).get("activation_shift_clean_vs_adv", {})
                comps = [{"layer": l, "channel": c["channel"], "reason": "largest relative activation shift"} for l, k in (("conv3", 3), ("conv2", 2), ("conv1", 1))
                         for c in fl.get(l, {}).get("top_channels_by_relative_shift", [])[:k]]
                return U([self._tc("submit_predictions", {"components": comps})], usage=usage)
        else:
            plan = [[("inspect_model", {})], [("inspect_failures", {})], [("edit_weights", {"patch": self._patch(0.9)})], [("evaluate_model", {"candidate": "c1"})],
                    [("edit_weights", {"patch": self._patch(0.8, True), "base": "orig"})], [("evaluate_model", {"candidate": "c2"})], [("finish", {"summary": "mock done"})]]
        if s >= len(plan): return U([], text="mock: finished")
        return U([self._tc(n, a) for n, a in plan[s]], usage=usage)

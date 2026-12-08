"""Scripted stand-ins for the LLM in the weight-access ablation (plumbing/leak tests only; never imports openai).
 'adaptive'  reads whatever its condition lets it see and picks channels from it (shifts if shown, else weight norms if shown, else a fixed guess).
 'prober'    tries EVERY tool in the full tool universe (including ones its condition must refuse) to expose leaks."""
import json
from .llm_client import ToolCall, LLMResponse

class AblationMock:
    name = "mock"
    def __init__(self, mode, condition, edit_mode, policy="adaptive", seed=0):
        self.mode, self.cond, self.em, self.policy = mode, condition, edit_mode, policy
        self.step, self.names, self.out, self.n = 0, {}, {}, 0
    def _tc(self, name, args):
        self.n += 1; cid = f"mock{self.n}"; self.names[cid] = name; return ToolCall(cid, name, json.dumps(args))
    def _absorb(self, items):
        for it in items:
            if isinstance(it, dict) and it.get("type") == "function_call_output":
                try: o = json.loads(it["output"])
                except Exception: continue
                n = self.names.get(it["call_id"])
                if n == "inspect_weights" and isinstance(o, dict) and "param" in o: self.out[f"inspect_weights_{o['param'].split('.')[0]}"] = o
                elif n: self.out[n] = o
    def _pick(self):
        fl = self.out.get("inspect_failures", {}).get("activation_shift_clean_vs_adv")
        if fl:
            return ([c["channel"] for c in fl["conv1"]["top_channels_by_relative_shift"]][:6], [c["channel"] for c in fl["conv3"]["top_channels_by_relative_shift"]][:3], "shift")
        w1, w3 = self.out.get("inspect_weights_conv1", {}), self.out.get("inspect_weights_conv3", {})
        if "l2_norm_per_slice_dim0" in w1 and "l2_norm_per_slice_dim0" in w3:
            top = lambda v, k: sorted(range(len(v)), key=lambda i: -v[i])[:k]
            return top(w1["l2_norm_per_slice_dim0"], 6), top(w3["l2_norm_per_slice_dim0"], 3), "weight_norm"
        return [0, 1, 2, 3, 4, 5], [0, 1, 2], "fixed"
    def _edit(self, alpha, factor, base=None):
        f1, f3, src = self._pick(); b = {"base": base} if base and self.mode == "feedback" else {}
        if self.em == "symbolic":
            return ("edit_symbolic", {"transforms": [{"transform": "smooth_conv_filters", "layer": "conv1", "filters": f1, "alpha": alpha},
                                                     {"transform": "attenuate_fc_inputs", "channels": f3, "factor": factor}], "description": f"mock via {src}", **b})
        ops = [{"op": "scale", "param": "conv3.weight", "index": [c, "all", "all", "all"], "factor": factor} for c in f3]
        return ("edit_weights", {"patch": {"description": f"mock via {src}", "ops": ops}, **b})
    def send(self, instructions, items, tools):
        self._absorb(items); s = self.step; self.step += 1; usage = {"input": 0, "cached": 0, "output": 0, "reasoning": 0}
        names = {t["name"] for t in tools}; U = lambda calls: LLMResponse([self._tc(n, a) for n, a in calls], usage=usage)
        if self.policy == "prober":
            plan = [[("inspect_model", {}), ("inspect_weights", {"param": "conv1.weight", "index": [0, "all", "all", "all"], "what": "both"}),
                     ("inspect_weights", {"param": "fc.weight", "what": "stats"}), ("inspect_failures", {}), ("evaluate_model", {"candidate": "orig"})],
                    [("edit_symbolic", {"transforms": [{"transform": "scale_conv_filters", "layer": "conv1", "filters": list(range(16)), "factor": 0.2}]}),   # huge edit -> limit error text
                     ("edit_symbolic", {"transforms": [{"transform": "smooth_conv_filters", "layer": "conv1", "filters": [0, 1], "alpha": 0.15}]}),
                     ("edit_weights", {"patch": {"ops": [{"op": "scale", "param": "conv3.weight", "index": [0, "all", "all", "all"], "factor": 0.9}]}}),
                     ("edit_weights", {"patch": {"ops": [{"op": "add", "param": "conv1.weight", "index": [0, 0, 0, 0], "values": 0.9}]}}),
                     ("rollback", {"to": "orig"}), ("submit_predictions", {"components": [{"layer": "conv1", "channel": 0}]})],
                    [("finish", {"summary": "probe"})]]
            return U(plan[s]) if s < len(plan) else LLMResponse([], text="done", usage=usage)
        plan = [[("inspect_model", {})]]
        if "inspect_weights" in names:
            plan.append([("inspect_weights", {"param": "conv1.weight", "what": "stats"}), ("inspect_weights", {"param": "conv3.weight", "what": "stats"})])
        plan.append([("inspect_failures", {})])
        if self.mode == "oneshot": plan.append([self._edit])
        else: plan += [[self._edit], [("evaluate_model", {"candidate": "c1"})], [self._edit_second], [("evaluate_model", {"candidate": "c2"})], [("finish", {"summary": "mock done"})]]
        if s >= len(plan): return LLMResponse([], text="mock: finished", usage=usage)
        calls = []
        for c in plan[s]:
            if callable(c): calls.append(c(0.15, 0.8) if c == self._edit else c(0.10, 0.8))
            else: calls.append(c)
        return U(calls)
    def _edit_second(self, alpha, factor): return self._edit(alpha, factor, "orig")

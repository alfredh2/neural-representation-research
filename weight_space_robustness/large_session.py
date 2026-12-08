"""Track B: bounded weight-inspection session for the larger CNN (same module names as SmallCNN, so the existing EditSession, patch validator, symbolic transforms and access-control layer are reused).
Adds ONE read-only tool, `channel_stats`, and objective-specific prompts (clean accuracy OR PGD robustness; never both). Four information conditions (letters as in weight_space_robustness/access.py):
  B  weights only        architecture + numerical weights (channel_stats, bounded raw values); NO adversarial diagnostics
  A  diagnostics only    architecture + adversarial failure / activation-shift summaries (dev split); NO numerical weights
  C  weights + diag      both
  D  architecture only   neither (same editing operations)
Every condition has the same edit tool, the same limits and the same (zero) candidate-evaluation budget in the one-shot protocol.
Weight reads stay budgeted by cfg['budget']['max_weight_floats'] (values); channel_stats outputs are small fixed-size tables (<= 128 rows). Everything returned is logged by access_log/events."""
import copy
from .weight_tools import EditSession, tool_specs, ToolError
from .models import n_params
from .mechanism import lap_planes
from . import access

CS_DOC = ("Per-channel/row summary table of one layer computed from the numerical weights: for conv1/2/3 one row per OUTPUT channel with incoming-weight L2 norm, max |weight|, bias, outgoing-weight L2 norm "
          "(the next layer's weights reading that channel; for conv3 the fc columns it feeds), and the relative high-frequency energy of its 3x3 kernels; for fc one row per class (row norm, bias) plus per-conv3-channel column norms.")

def large_cfg(cfg, channels=(64, 128, 128), pool_out=3):
    c = copy.deepcopy(cfg); c["model"] = {**cfg["model"], "channels": list(channels), "pool_out": pool_out}; return c

LARGE_INFO = {"D": "INFORMATION: you know the architecture (shapes and forward pass) only. You receive NO numerical weights, NO weight statistics, NO adversarial diagnostics, failure summaries, data or measurements of any kind.",
              "A": "INFORMATION: you know the architecture and can request adversarial failure summaries including per-channel activation-shift diagnostics computed on a development split. NO tool returns numerical weight values or weight statistics.",
              "B": "INFORMATION: you know the architecture and can read the numerical weights (per-channel summary tables and a budget of raw values). You receive NO adversarial diagnostics, failure summaries, data or measurements of any kind.",
              "C": "INFORMATION: you know the architecture, can read the numerical weights (per-channel summary tables and a budget of raw values), and can request adversarial failure summaries including per-channel activation-shift diagnostics computed on a development split."}

GOALS = {"clean": "Goal: by editing parameters, increase ORDINARY (clean) classification accuracy on held-out images. There is no adversary in this task.",
         "robust": "Goal: by editing parameters, increase robust accuracy under white-box L-infinity PGD (eps 0.025-0.10, raw [0,1] pixels) WITHOUT lowering clean accuracy by more than ~2 points."}

class LargeSession(EditSession):
    def __init__(self, model, dev_split, cfg, objective="clean", condition="B", edit_mode="numeric"):
        assert objective in GOALS and condition in ("A", "B", "C", "D")      # B weights | A diagnostics | C both | D neither
        super().__init__(model, dev_split, cfg, "oneshot", condition, edit_mode); self.objective = objective

    def system_prompt(self):
        tool = access.edit_tool(self.edit_mode); n = n_params(self.store.model)
        common = (f"You are a research assistant doing weight-space programming on a trained CNN with {n:,} parameters, editing its parameters directly (no training). "
                  "Task: the network classifies 28x28 Fashion-MNIST images (10 classes).\n" + GOALS[self.objective] + "\n"
                  "Hard rules: you have no code execution, no gradients, no optimiser, and no training. Do not try to game the evaluator. Facts: positively scaling all logits or adding one constant to all output biases does not change predictions. "
                  "The network is far too large to read in full: inspection is bounded (a budget of weight values, per-channel summary tables); be economical and choose what to inspect.")
        return "\n".join([common, LARGE_INFO[self.condition], access.EDIT[self.edit_mode], access.MODE["oneshot"].format(tool=tool)])

    def specs(self):
        s = [x for x in tool_specs("oneshot", self.condition, self.edit_mode)]
        if self.fl["weights"]: s.insert(2, {"type": "function", "name": "channel_stats", "description": CS_DOC, "parameters": {"type": "object", "properties": {"layer": {"type": "string", "enum": ["conv1", "conv2", "conv3", "fc"]}}, "required": ["layer"], "additionalProperties": False}})
        if not self.fl["shifts"]: s = [x for x in s if x["name"] != "inspect_failures"]       # no adversarial diagnostics at all unless the condition has them
        return s

    def _budgets(self):                                              # only budgets for tools the condition actually has; evaluation budget is 0 for everyone (one-shot)
        b = super()._budgets()
        if not self.fl["shifts"]: b.pop("inspect_failures_remaining", None)
        return b

    def t_inspect_model(self):
        r = super().t_inspect_model(); r["threat_model"] = "n/a (clean-accuracy objective)" if self.objective == "clean" else r["threat_model"]; r["goal"] = GOALS[self.objective]; r["budgets"] = self._budgets()
        r["task"] = r["task"] + " Larger variant: conv channels 64/128/128, adaptive-avgpool 3x3 -> fc 1152 -> 10."; return r

    def t_channel_stats(self, layer):
        if layer not in ("conv1", "conv2", "conv3", "fc"): raise ToolError("layer must be conv1, conv2, conv3 or fc")
        sd = self.store.cands[self.store.current].sd; r = lambda v: round(float(v), 4)
        if layer == "fc":
            W = sd["fc.weight"].double(); n3 = sd["conv3.weight"].shape[0]; P = W.shape[1] // n3
            return {"layer": "fc", "channel_table": {"class_row_norm": [r(v) for v in W.norm(dim=1)], "class_bias": [r(v) for v in sd["fc.bias"].double()],
                    "conv3_channel_column_norm": [r(v) for v in W.reshape(10, n3, P).transpose(0, 1).flatten(1).norm(dim=1)]}}
        W = sd[f"{layer}.weight"].double(); nxt = {"conv1": "conv2.weight", "conv2": "conv3.weight"}.get(layer)
        outn = sd[nxt].double().transpose(0, 1).flatten(1).norm(dim=1) if nxt else sd["fc.weight"].double().reshape(10, W.shape[0], -1).transpose(0, 1).flatten(1).norm(dim=1)
        K = W.reshape(W.shape[0], -1, 9); hf = (lap_planes(W).reshape_as(K).norm(dim=(1, 2)) / (K.norm(dim=(1, 2)) + 1e-9))
        return {"layer": layer, "channel_table": {"n_channels": W.shape[0], "in_l2": [r(v) for v in W.flatten(1).norm(dim=1)], "max_abs": [r(v) for v in W.flatten(1).abs().amax(1)],
                "bias": [r(v) for v in sd[f"{layer}.bias"].double()], "out_l2": [r(v) for v in outn], "rel_hf_energy": [r(v) for v in hf]}}

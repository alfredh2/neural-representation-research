"""Tool-calling loop shared by all conditions. The agent only ever calls EditSession.call() (allowlisted tools)."""
import json
from .llm_client import BudgetExceeded, BackendError

SYSTEM = """You are a research assistant doing weight-space programming: you read the numerical weights of a small trained CNN and edit them directly.
Task: the network classifies 28x28 Fashion-MNIST images (10 classes). It is vulnerable to L-infinity adversarial perturbations (PGD) on raw [0,1] pixels.
Goal: by editing weights, increase the perturbation size needed to fool it (robust accuracy at eps 0.025-0.10) WITHOUT lowering clean accuracy by more than ~2 points.
Hard rules: you have no code execution, no gradients, no optimiser, and no training. Every change must be an explicit, interpretable weight edit given through the edit_weights tool,
and you must reason from the actual weights and failure summaries. Do not try to game the evaluator. Facts: positively scaling all logits or adding one constant to all output biases does not change predictions.
Be economical: weight retrieval and evaluations are budgeted; prefer targeted slices and statistics over dumping tensors."""

CONDITION = {
 "oneshot": "CONDITION: ONE-SHOT. Inspect as needed (budgeted), then submit exactly ONE patch with edit_weights. You cannot evaluate it first and the session ends when it is applied.",
 "feedback": "CONDITION: FEEDBACK-GUIDED. You may inspect, propose patches (edit_weights), evaluate candidates on DEV data (evaluate_model, limited calls), roll back, and revise. Call finish when done; the harness picks the final model by a held-out validation objective (max robust accuracy at eps=0.05 subject to clean-accuracy drop <= 2 points), which you cannot see.",
 "interpret": "CONDITION: INTERPRETATION ONLY. Do not edit. Inspect the network, then call submit_predictions listing up to 12 conv channels (layer, channel) you believe contribute disproportionately to adversarial vulnerability, each with a short reason. Predictions are recorded and later tested by ablation against random controls.",
}

def _sha(x):
    import hashlib; return hashlib.sha256(x.encode()).hexdigest()[:16]

def run_agent(backend, session, cfg, log=lambda e: None):
    mode = session.mode; tools = session.specs(); maxc = cfg["budget"]["max_tool_output_chars"]
    abl = getattr(session, "condition", None) is not None
    system = session.system_prompt() if abl else SYSTEM + "\n" + CONDITION[mode]
    hint = session.edit_tool if abl else "edit_weights"
    log({"event": "prompt", "system": system, "system_sha": _sha(system), "tools": tools, "tools_sha": _sha(json.dumps(tools, sort_keys=True))})
    items = [{"role": "user", "content": "Begin. Start with inspect_model."}]
    turns, nudged, reason = 0, False, None
    while not session.done:
        try: resp = backend.send(system, items, tools)
        except BudgetExceeded as e: reason = f"budget: {e}"; break
        except BackendError as e: reason = f"backend_error: {e}"; break
        turns += 1
        log({"event": "llm_response", "turn": turns, "usage": resp.usage, "cost": resp.cost, "status": resp.status, "incomplete": resp.incomplete_reason,
             "text": resp.text[:2000], "tool_calls": [(t.name, t.arguments[:4000]) for t in resp.tool_calls]})
        if not resp.tool_calls:
            if resp.status == "incomplete": reason = f"incomplete: {resp.incomplete_reason}"; break
            if nudged: reason = "model stopped without completing"; break
            nudged = True; items = [{"role": "user", "content": f"Use the tools to complete the task (e.g. {hint} / finish / submit_predictions)."}]; continue
        items = []
        for tc in resp.tool_calls:
            try: args = json.loads(tc.arguments or "{}")
            except json.JSONDecodeError as e: res = {"error": f"arguments not valid JSON: {e}"}
            else: res = session.call(tc.name, args)
            out = json.dumps(res)
            if len(out) > maxc: out = json.dumps({"error": f"tool output {len(out)} chars exceeds limit {maxc}; request less"})
            log({"event": "tool", "name": tc.name, "args": tc.arguments[:4000], "result": out, "out_sha": _sha(out)})   # FULL output (<= max_tool_output_chars): exactly what the model received
            items.append({"type": "function_call_output", "call_id": tc.call_id, "output": out})
    if reason is None: reason = "session_done"
    return {"turns": turns, "terminated": reason}

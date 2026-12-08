"""Runner for the tool-free in-context experiment: prompt -> ONE model call -> strict parse -> deterministic apply -> local VALIDATION evaluation.
The held-out test split is never loaded here. Artifacts go to results/inweights*/ and checkpoints/edited/inweights/ only."""
import json, pathlib, time
import torch
from .config import ROOT
from .models import load_checkpoint, build_model
from .patching import PatchLimits, PatchError
from .llm_client import Budget, Ledger, OpenAIBackend, LLMResponse, BackendError, BudgetExceeded
from .evaluate import evaluate_suite, min_eps_summary
from .experiments import _acfg, save_result
from . import cleanacc
from .inweights import build_prompt, extract_json, apply_edits, ParseError, DECIMALS, shuffle_state
from . import access

OUT = "results/inweights"; CKPT = "checkpoints/edited/inweights"; CLEAN_OUT = "results/inweights_clean"; CLEAN_CKPT = "checkpoints/edited/inweights_clean"
PROTECTED = ("results/llm", "results/baseline", "results/controls", "results/mock", "results/mechanism", "results/ablation", "results/ablation_stage1", "results/ablation_mock", "checkpoints/edited/ablation")

def _check_out(out_dir):
    p = pathlib.Path(out_dir).resolve(); rel = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
    if any(rel == q or rel.startswith(q + "/") for q in PROTECTED) or (rel.startswith("checkpoints/edited") and not rel.startswith(CKPT)):
        raise ValueError(f"refusing to write into protected artifact directory {rel!r}")

_enc = None
def count_tokens(text):
    """Approximate token count with tiktoken o200k_base (the target model's tokenizer is not public to us). Falls back to chars/3."""
    global _enc
    try:
        import tiktoken; _enc = _enc or tiktoken.get_encoding("o200k_base"); return len(_enc.encode(text)), "tiktoken:o200k_base"
    except Exception: return len(text) // 3 + 1, "chars/3 (pessimistic)"

def projected_cost(cfg, in_tokens, out_tokens, cached=0):
    P = cfg["pricing_usd_per_1m"]; return ((in_tokens - cached) * P["input"] + cached * P["cached_input"] + out_tokens * P["output"]) / 1e6

def worst_case(cfg, in_tokens, margin=1.15):
    """Hard upper bound of one call: (margin x estimated) input tokens, all uncached, plus max_output_tokens at the output price."""
    return projected_cost(cfg, int(in_tokens * margin), cfg["llm"]["max_output_tokens"])

def val_eval(model, val, cfg):
    a = _acfg(cfg)
    return {"standard": evaluate_suite(model, val.x, val.y, a, "standard", a["eps_sweep"]), "strong": evaluate_suite(model, val.x, val.y, a, "strong", a["eps_sweep"]),
            "min_eps": min_eps_summary(model, val.x, val.y, a)}

def deltas(o, e):
    nf = lambda d: {float(k): v for k, v in d.items()}
    return {"clean": e["strong"]["clean"] - o["strong"]["clean"], "robust_standard": {k: v - nf(o["standard"]["robust"])[k] for k, v in nf(e["standard"]["robust"]).items()},
            "robust_strong": {k: v - nf(o["strong"]["robust"])[k] for k, v in nf(e["strong"]["robust"]).items()},
            "min_eps_median": e["min_eps"]["median"] - o["min_eps"]["median"], "min_eps_mean": e["min_eps"]["mean"] - o["min_eps"]["mean"]}

def clean_val_eval(orig, m, sd0, new_sd, val, cfg):
    """Primary: clean accuracy / CE / per-class / confusion + paired test on VALIDATION. Secondary: PGD robustness (standard + strong) as a trade-off check."""
    o, e = cleanacc.clean_metrics(orig, val.x, val.y), cleanacc.clean_metrics(m, val.x, val.y)
    ro, re_ = val_eval(orig, val, cfg), val_eval(m, val, cfg)
    return {"clean_orig": o, "clean_edited": e, "clean_compare": cleanacc.compare(o, e, val.y), "edit_stats": cleanacc.edit_stats(sd0, new_sd),
            "robust_orig": ro, "robust_edited": re_, "robust_delta": deltas(ro, re_)}

class CannedBackend:
    """Mock model: returns a fixed text in ONE response (plumbing/tests only; never imports openai)."""
    name = "mock"
    def __init__(self, text, usage=None): self.text, self.calls, self.usage = text, 0, usage or {"input": 0, "cached": 0, "output": 0, "reasoning": 0}
    def send(self, instructions, items, tools):
        self.calls += 1; return LLMResponse([], text=self.text, usage=dict(self.usage), cost=0.0, response_id="mock", status="completed")

def run_inweights(seed, cfg, splits, device, backend_kind="mock", mock_text=None, out_dir=OUT, tag="r0", allow_real_api=False, ledger_path=None,
                  ckpt_dir=CKPT, force=False, evaluate=True, variant="real", shuffle_seed=12345, objective="robust"):
    if objective.startswith("clean"):                           # clean-objective runs never share a directory with the robustness runs
        out_dir = CLEAN_OUT if out_dir == OUT else out_dir; ckpt_dir = CLEAN_CKPT if ckpt_dir == CKPT else ckpt_dir
    out = ROOT / out_dir; _check_out(out); out.mkdir(parents=True, exist_ok=True); name = f"inweights_seed{seed}_{tag}"
    if (out / f"{name}.json").exists() and not force: raise FileExistsError(f"{name}.json exists; refusing to overwrite (use a new tag)")
    ck = ROOT / f"checkpoints/baseline_seed{seed}.pt"; orig, _ = load_checkpoint(ck, cfg, device); orig.eval()
    sd0 = {k: v.detach().clone() for k, v in orig.state_dict().items()}; params = {n for n, _ in orig.named_parameters()}
    limits = PatchLimits.from_cfg(cfg["patch_limits"])
    view = shuffle_state(sd0, shuffle_seed) if variant == "shuffled" else sd0          # what the MODEL SEES; patches are always applied to sd0 (the true checkpoint)
    system, user, n_values = build_prompt(view, limits, variant=variant, objective=objective)
    assert n_values == sum(p.numel() for p in orig.parameters())
    est_in, tok_method = count_tokens(system + "\n" + user); wc = worst_case(cfg, est_in)
    real = backend_kind == "openai"
    (out / f"{name}.prompt.json").write_text(json.dumps({"system": system, "user": user}, indent=1))
    (out / f"{name}.prompt.txt").write_text("### SYSTEM\n" + system + "\n\n### USER\n" + user)
    meta = {"name": name, "seed": seed, "tag": tag, "n_params_in_prompt": n_values, "decimals": DECIMALS, "prompt_sha": access.sha(system + user), "est_input_tokens": est_in,
            "token_method": tok_method, "worst_case_usd": round(wc, 4), "session_cap_usd": cfg["budget"]["max_session_usd"], "max_output_tokens": cfg["llm"]["max_output_tokens"],
            "reasoning_effort": cfg["llm"]["reasoning_effort"], "tools_offered": [], "diagnostics_in_prompt": False, "feedback": False, "variant": variant, "shuffle_seed": shuffle_seed if variant == "shuffled" else None,
            "values_in_prompt": variant != "noweights", "objective": objective}
    if real and wc > cfg["budget"]["max_session_usd"]:
        raise BudgetExceeded(f"worst-case cost ${wc:.2f} (input ~{est_in} tok x1.15 + {cfg['llm']['max_output_tokens']} output tok) exceeds session cap ${cfg['budget']['max_session_usd']}; refusing before any call")
    budget = Budget(cfg, Ledger(ledger_path or ROOT / "results/api_ledger.json", cfg["budget"]["global_cap_usd"]) if real else None)
    backend = OpenAIBackend(cfg, budget, allow_real_api) if real else CannedBackend(mock_text or "")
    meta.update(backend=backend.name, model=cfg["llm"]["model"] if real else "mock", base_url=getattr(backend, "base_url", None), is_mock=not real)
    ev = open(out / f"{name}.events.jsonl", "w")
    def log(e): ev.write(json.dumps({"t": time.time(), **e}, default=str) + "\n"); ev.flush()
    log({"event": "start", **meta})
    res = {**meta, "status": None, "failure": None}
    try: r = backend.send(system, [{"role": "user", "content": user}], [])          # THE ONLY MODEL CALL. No retry, ever.
    except (BudgetExceeded, BackendError) as e:
        res.update(status="api_failure", failure=str(e)[:500], usage=budget.summary(), n_llm_calls=getattr(backend, "calls", budget.calls)); log({"event": "api_failure", "error": str(e)[:500]})
        ev.close(); save_result(res, out, name); return res
    (out / f"{name}.response.txt").write_text(r.text or "")
    res.update(usage=budget.summary() if real else r.usage, usage_raw=r.usage, cost_usd=r.cost, n_llm_calls=1, response_status=r.status, incomplete_reason=r.incomplete_reason, response_id=r.response_id,
               response_chars=len(r.text or ""), actual_input_tokens=r.usage.get("input"), actual_output_tokens=r.usage.get("output"), actual_reasoning_tokens=r.usage.get("reasoning"),
               token_estimate_error=(est_in / r.usage["input"] - 1) if r.usage.get("input") else None)
    log({"event": "response", "status": r.status, "incomplete": r.incomplete_reason, "usage": r.usage, "cost": r.cost, "text": r.text})
    try:
        if r.status != "completed" and not (r.text or "").strip(): raise ParseError(f"no answer: response status {r.status!r} ({r.incomplete_reason})")
        obj = extract_json(r.text); res["answer"] = {"hypothesis": obj.get("hypothesis"), "evidence": obj.get("evidence"), "confidence": obj.get("confidence"), "edits": obj["edits"]}
        new_sd, st = apply_edits(obj["edits"], sd0, params, limits)
    except (ParseError, PatchError) as e:
        res.update(status="invalid_patch", failure=f"{type(e).__name__}: {e}"); log({"event": "invalid_patch", "error": str(e)}); ev.close()
        save_result(res, out, name); return res                                  # reported as a failure; NO repair attempt, NO evaluation
    cdir = ROOT / ckpt_dir; cdir.mkdir(parents=True, exist_ok=True); torch.save({"state_dict": new_sd, "patch": obj["edits"]}, cdir / f"{name}.pt")
    res.update(status="applied", edit=st, applied_patch=obj["edits"])
    if evaluate and objective.startswith("clean"):
        m = build_model(cfg).to(device); m.load_state_dict(new_sd); m.eval()
        res.update(report_split="val", **clean_val_eval(orig, m, sd0, new_sd, splits.val, cfg))
    elif evaluate:
        m = build_model(cfg).to(device); m.load_state_dict(new_sd); m.eval()
        o, e = val_eval(orig, splits.val, cfg), val_eval(m, splits.val, cfg)           # VALIDATION only; fresh attacks on each model
        res.update(report_split="val", orig_eval=o, edited_eval=e, delta=deltas(o, e),
                   constraint_clean_drop_ok=(o["strong"]["clean"] - e["strong"]["clean"]) <= _acfg(cfg)["selection"]["max_clean_drop"])
    log({"event": "end", "status": res["status"]}); ev.close(); save_result(res, out, name); return res

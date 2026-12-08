"""Track B: ONE-SHOT direct weight editing of the larger (233,610-parameter) CNN under four information conditions.
  B weights only | A diagnostics only | C weights + diagnostics | D architecture only   (same symbolic edit operations, same limits, no candidate-evaluation feedback)
Pipeline: DEV split -> everything the LLM can see (diagnostics) | VAL split -> evaluation of the committed edit (matched fresh PGD, paired with the original) | TEST split -> never loaded here.
One model session per condition; the committed edit is NOT selected on any measurement (nothing measured is shown to the model before it commits)."""
import json, pathlib, time, hashlib, copy
import torch
from scipy.stats import binomtest
from .config import ROOT
from .models import load_checkpoint, n_params
from .large_session import LargeSession
from .llm_agent import run_agent
from .llm_client import Budget, Ledger, OpenAIBackend, LLMResponse, ToolCall
from .patching import edit_stats
from .symbolic import compile_transforms
from .mechanism import Measurer, paired_ci, shift_diagnostics, topk
from .ablation_mock import AblationMock
from .experiments import save_result, _acfg
from . import access

LARGE_CKPT = "checkpoints/large_cnn_seed0.pt"; TB_OUT = "results/track_b/sessions"; TB_CKPT = "checkpoints/edited/track_b"
NAMES = {"B": "weights_only", "A": "diagnostics_only", "C": "weights_and_diagnostics", "D": "architecture_only"}
EPS = (0.025, 0.05); PRIMARY = 0.025; MAX_CLEAN_DROP = 0.02
PROTECTED = ("results/llm", "results/baseline", "results/controls", "results/mock", "results/mechanism", "results/ablation", "results/inweights", "results/inweights_clean", "results/track_a", "checkpoints/edited/ablation", "checkpoints/edited/inweights")

def _check_out(out_dir, ckpt_dir=None):
    for d, ok in ((out_dir, TB_OUT.rsplit("/", 1)[0]), (ckpt_dir, TB_CKPT)):
        if d is None: continue
        p = pathlib.Path(d).resolve(); rel = str(p.relative_to(ROOT)) if p.is_relative_to(ROOT) else str(p)
        if any(rel == q or rel.startswith(q + "/") for q in PROTECTED): raise ValueError(f"refusing to write into protected artifact directory {rel!r}")

def load_large(cfg, device, path=LARGE_CKPT):
    m, ck = load_checkpoint(ROOT / path, cfg, device); m.eval()
    assert n_params(m) == 233610 and ck["cfg_model"] == {"channels": [64, 128, 128], "pool_out": 3}, "not the 233,610-parameter larger CNN"
    return m, ck

def _ckpt_sha(path): return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()[:16]

# ---- paired evaluation on VALIDATION (matched fresh attacks; orig masks computed once with the same seeds) -----------------------------------------------
def mcnemar(a, b):
    """a, b boolean per-sample correctness before / after. -> (fixed, broken, exact two-sided p)."""
    fixed, broken = int((~a & b).sum()), int((a & ~b).sum()); n = fixed + broken
    return fixed, broken, float(binomtest(min(fixed, broken), n, 0.5).pvalue) if n else 1.0

def paired_report(M, sd, name, **meta):
    """M = Measurer on the validation split. Returns deltas (percentage points) with paired bootstrap CI + exact McNemar for clean and each eps."""
    r = M(name, sd, **meta); masks, base = M.last_masks, M.base; out = {**r, "paired": {}}
    for k in ("clean", *M.eps):
        d, lo, hi = paired_ci(base[k], masks[k]); fx, br, p = mcnemar(base[k], masks[k])
        out["paired"][str(k)] = {"delta_pp": 100 * d, "ci95_pp": [100 * lo, 100 * hi], "fixed": fx, "broken": br, "mcnemar_p": p}
    out["clean_constraint_ok"] = bool(-out["d_clean"] <= MAX_CLEAN_DROP + 1e-12); return out

def param_changes(sd0, sd1, params):
    """Exact numerical parameter changes: per tensor count / norms / relative L2 / which output rows (filters, classes) changed and by how much."""
    st = edit_stats(sd0, sd1, params); rows = {}
    for n in params:
        d = (sd1[n].double() - sd0[n].double()); d = d.reshape(d.shape[0], -1) if d.ndim > 1 else d[:, None]; ch = (d.abs().amax(1) > 0).nonzero().flatten().tolist()
        if ch:
            rows[n] = {"changed_rows": ch, "n_changed_rows": len(ch), "row_l2_delta": [round(float(d[i].norm()), 6) for i in ch], "n_changed_values": int((d != 0).sum()), "rel_l2": st["per_tensor"][n]["rel_l2"]}
    return {"n_changed": st["n_changed"], "frac_changed": st["frac_changed"], "l1": st["l1"], "l2": st["l2"], "linf": st["linf"], "tensors": rows}

# ---- reference edits (same symbolic operations; usable by humans / heuristics / random controls) ---------------------------------------------------------------
LAYER_N = {"conv1": 64, "conv2": 128, "conv3": 128}
def smooth_all(layer="conv1", alpha=0.05): return [{"transform": "smooth_conv_filters", "layer": layer, "filters": list(range(LAYER_N[layer])), "alpha": alpha}]

def diag_heuristic(orig, dev, acfg, eps, k1=24, k3=12, alpha=0.15, factor=0.8):
    """Diagnostics-only heuristic (dev split only): smooth the conv1 filters with the largest relative activation shift under PGD, attenuate the fc inputs of the conv3 channels with the largest shift."""
    d = shift_diagnostics(orig.eval(), dev, acfg, eps); c1, c3 = topk(d["conv1"]["rel"], k1), topk(d["conv3"]["rel"], k3)
    sm = {"transform": "smooth_conv_filters", "layer": "conv1", "filters": c1, "alpha": alpha}; at = {"transform": "attenuate_fc_inputs", "channels": c3, "factor": factor}
    return {"diag_h_conv1": [sm], "diag_h_fc": [at], "diag_h_both": [sm, at]}, {"conv1": c1, "conv3": c3}

def weight_heuristic(sd, k1=24, k3=12, alpha=0.15, factor=0.8):
    """Weight-statistics-only heuristic (no data): smooth the conv1 filters with the highest relative high-frequency energy, attenuate the fc inputs of the conv3 channels with the largest fc column norm."""
    from .mechanism import lap_planes
    W = sd["conv1.weight"].double(); K = W.reshape(W.shape[0], -1, 9); hf = lap_planes(W).reshape_as(K).norm(dim=(1, 2)) / (K.norm(dim=(1, 2)) + 1e-9)
    n3 = sd["conv3.weight"].shape[0]; col = sd["fc.weight"].double().reshape(10, n3, -1).transpose(0, 1).flatten(1).norm(dim=1)
    c1, c3 = topk(hf.cpu(), k1), topk(col.cpu(), k3)
    sm = {"transform": "smooth_conv_filters", "layer": "conv1", "filters": c1, "alpha": alpha}; at = {"transform": "attenuate_fc_inputs", "channels": c3, "factor": factor}
    return {"wstat_h_conv1": [sm], "wstat_h_fc": [at], "wstat_h_both": [sm, at]}, {"conv1": c1, "conv3": c3}

def matched_random(transforms, rng):
    """Same transform types / layers / strengths / numbers of filters or channels as `transforms`; the indices are resampled uniformly at random."""
    out = []
    for t in transforms:
        n = LAYER_N[t["layer"]] if "layer" in t else LAYER_N["conv3"]; key = "filters" if "filters" in t else "channels"
        out.append({**t, key: sorted(int(i) for i in rng.choice(n, size=len(t[key]), replace=False))})
    return out

def apply_transforms(sd0, transforms, params, limits): return compile_transforms(transforms, sd0, params, limits)

# ---- mock LLM (plumbing only): uses exactly the information its condition offers -----------------------------------------------------------------------------
class LargeMock:
    name = "mock"
    def __init__(self, condition, k=6, alpha=0.15, factor=0.8):
        self.cond, self.k, self.alpha, self.factor = condition, k, alpha, factor; self.step, self.names, self.out, self.n = 0, {}, {}, 0
    def _tc(self, name, args): self.n += 1; cid = f"mock{self.n}"; self.names[cid] = name; return ToolCall(cid, name, json.dumps(args))
    def _absorb(self, items):
        for it in items:
            if isinstance(it, dict) and it.get("type") == "function_call_output":
                try: o = json.loads(it["output"])
                except Exception: continue
                n = self.names.get(it["call_id"])
                if n == "channel_stats" and isinstance(o, dict) and "layer" in o: self.out[f"channel_stats_{o['layer']}"] = o
                elif n: self.out[n] = o
    def _pick(self):
        sh = self.out.get("inspect_failures", {}).get("activation_shift_clean_vs_adv"); cs1, csf = self.out.get("channel_stats_conv1"), self.out.get("channel_stats_fc")
        if sh: return [c["channel"] for c in sh["conv1"]["top_channels_by_relative_shift"]][:self.k], [c["channel"] for c in sh["conv3"]["top_channels_by_relative_shift"]][:self.k], "shift"
        if cs1 and csf:
            top = lambda v, k: sorted(range(len(v)), key=lambda i: -v[i])[:k]
            return top(cs1["channel_table"]["rel_hf_energy"], self.k), top(csf["channel_table"]["conv3_channel_column_norm"], self.k), "weight_stats"
        return list(range(self.k)), list(range(self.k)), "fixed"
    def send(self, instructions, items, tools):
        self._absorb(items); names = {t["name"] for t in tools}; usage = {"input": 0, "cached": 0, "output": 0, "reasoning": 0}
        plan = [[("inspect_model", {})]]
        if "channel_stats" in names: plan.append([("channel_stats", {"layer": "conv1"}), ("channel_stats", {"layer": "fc"})])
        if "inspect_failures" in names: plan.append([("inspect_failures", {})])
        if "inspect_weights" in names: plan.append([("inspect_weights", {"param": "conv1.weight", "index": [0, "all", "all", "all"], "what": "values"})])
        s = self.step; self.step += 1
        if s < len(plan): return LLMResponse([self._tc(n, a) for n, a in plan[s]], usage=usage)
        if s == len(plan):
            f1, f3, src = self._pick(); tr = [{"transform": "smooth_conv_filters", "layer": "conv1", "filters": f1, "alpha": self.alpha}, {"transform": "attenuate_fc_inputs", "channels": f3, "factor": self.factor}]
            return LLMResponse([self._tc("edit_symbolic", {"transforms": tr, "description": f"mock via {src}"})], usage=usage)
        return LLMResponse([], text="mock: finished", usage=usage)

# ---- session runner ----------------------------------------------------------------------------------------------------------------------------------
def run_large_session(condition, objective, backend_kind, cfg, splits, device, out_dir=TB_OUT, tag="p1", allow_real_api=False, ledger_path=None, force=False, ckpt_dir=TB_CKPT,
                      mock_policy="adaptive", budget=None, ckpt_path=LARGE_CKPT, edit_mode="symbolic"):
    """cfg must be a LARGE cfg (src.large_session.large_cfg). Real calls: Budget precheck is made a TRUE worst case (expected_output_tokens := max_output_tokens), so cfg['budget']['max_session_usd'] is a hard cap."""
    assert condition in NAMES and objective in ("robust", "clean")
    out = ROOT / out_dir; _check_out(out, ROOT / ckpt_dir); out.mkdir(parents=True, exist_ok=True); name = f"tb_{condition}_{objective}_{tag}"
    if (out / f"{name}.json").exists() and not force: raise FileExistsError(f"{name}.json exists; refusing to overwrite (use a new tag)")
    orig, ck = load_large(cfg, device, ckpt_path); real = backend_kind == "openai"; sd0 = {k: v.detach().clone() for k, v in orig.state_dict().items()}; params = {n for n, _ in orig.named_parameters()}
    session = LargeSession(orig, splits.dev, cfg, objective, condition, edit_mode)                # dev data only
    cfgb = copy.deepcopy(cfg); cfgb["budget"]["expected_output_tokens"] = cfg["llm"]["max_output_tokens"]
    budget = budget or Budget(cfgb, Ledger(ledger_path or ROOT / "results/api_ledger.json", cfg["budget"]["global_cap_usd"]) if real else None)
    if real: backend = OpenAIBackend(cfgb, budget, allow_real_api)
    elif mock_policy == "prober": backend = AblationMock("oneshot", condition, edit_mode, "prober", 0)
    else: backend = LargeMock(condition)
    model_id = cfg["llm"]["model"] if real else "mock"; ev = open(out / f"{name}.events.jsonl", "w")
    def log(e): ev.write(json.dumps({"t": time.time(), **e}, default=str) + "\n"); ev.flush()
    log({"event": "start", "run": name, "condition": condition, "condition_name": NAMES[condition], "objective": objective, "edit_mode": edit_mode, "backend": backend.name, "model": model_id,
         "base_url": getattr(backend, "base_url", None), "tag": tag, "session_cap_usd": cfg["budget"]["max_session_usd"], "max_output_tokens": cfg["llm"]["max_output_tokens"]})
    run = run_agent(backend, session, cfg, log); acc = session.access_summary(); log({"event": "end", **run, "usage": budget.summary(), "access": acc}); ev.close()
    st = session.store; committed = [c for c in st.cands if c != "orig"]; res = {
        "name": name, "condition": condition, "condition_name": NAMES[condition], "objective": objective, "edit_mode": edit_mode, "protocol": "oneshot", "tag": tag, "backend": backend.name, "model": model_id,
        "is_mock": backend.name == "mock", "terminated": run["terminated"], "n_llm_calls": run["turns"], "usage": budget.summary(), "access": acc, "access_log": session.access_log,
        "history": session.history, "system_prompt": session.system_prompt(), "system_prompt_sha": access.sha(session.system_prompt()), "tools_sha": access.sha(json.dumps(session.specs(), sort_keys=True)),
        "design": access.design_fingerprint(cfg, {"baseline_ckpt_sha": _ckpt_sha(ROOT / ckpt_path), "n_dev": len(splits.dev.y), "n_val": len(splits.val.y), "objective": objective, "primary": f"standard-tier PGD robust acc @ eps {PRIMARY} (val)"}),
        "status": "MOCK - plumbing only" if backend.name == "mock" else "PRELIMINARY single session", "committed": bool(committed)}
    if committed:
        cid = committed[-1]; c = st.cands[cid]; a = _acfg(cfg); v = splits.val
        res.update(patch=c.patch, param_changes=param_changes(sd0, c.sd, params), edit=c.stats)
        M = Measurer(orig, v, a, "standard", EPS); res["val_standard"] = paired_report(M, c.sd, name); res["val_standard"].pop("rel_l2", None)
        Ms = Measurer(orig, v, a, "strong", EPS); res["val_strong"] = paired_report(Ms, c.sd, name + "_strong")
        cdir = ROOT / ckpt_dir; cdir.mkdir(parents=True, exist_ok=True); torch.save({"state_dict": c.sd, "patch": c.patch}, cdir / f"{name}.pt")
    save_result(res, out, name); return res

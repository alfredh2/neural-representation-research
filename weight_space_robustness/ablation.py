"""Weight-access ablation runner (conditions A/B/C), deterministic symbolic heuristic baseline, and result bookkeeping.
Everything shares one pipeline: dev split -> LLM tools; val split -> harness selection (same rule for all methods); test split -> touched ONLY by
`finalize`, after the selected candidate is fixed. Originals (results/llm, checkpoints/*.pt, checkpoints/edited/*.pt) are never written here."""
import json, pathlib, time, hashlib
import torch
from .config import ROOT
from .models import load_checkpoint
from .weight_tools import EditSession
from .llm_agent import run_agent
from .llm_client import Budget, Ledger, OpenAIBackend
from .ablation_mock import AblationMock
from .experiments import select_candidate, finalize, save_result, _acfg
from .evaluate import evaluate_suite
from .patching import CandidateStore, PatchLimits
from .symbolic import compile_transforms
from .mechanism import shift_diagnostics, topk
from . import access

ABL_OUT = "results/ablation"; ABL_CKPT = "checkpoints/edited/ablation"
PROTECTED = ("results/llm", "results/baseline", "results/controls", "results/mock", "results/mechanism", "checkpoints/edited")

def _check_out(out_dir):
    rel = str(pathlib.Path(out_dir).resolve().relative_to(ROOT)) if pathlib.Path(out_dir).resolve().is_relative_to(ROOT) else str(out_dir)
    if any(rel == p or rel.startswith(p + "/") for p in PROTECTED if not rel.startswith(ABL_OUT)):
        raise ValueError(f"refusing to write into protected pilot artifact directory {rel!r}")

def finalize_val(orig_model, edited_model, splits, cfg, method, seed, stats, extra=None):
    """Stage-1 reporting: matched FRESH attacks on orig and edited model on the VALIDATION split only (standard + strong tiers). Never touches splits.test.
    NOTE: the edited candidate was selected on this same split (standard-tier eps=0.05), so its val numbers are optimistically biased."""
    a = _acfg(cfg); v = splits.val; nf = lambda d: {float(k): x for k, x in d.items()}
    o = {t: evaluate_suite(orig_model, v.x, v.y, a, t, a["eps_sweep"]) for t in ("standard", "strong")}
    e = {t: evaluate_suite(edited_model, v.x, v.y, a, t, a["eps_sweep"]) for t in ("standard", "strong")}
    d = lambda t: {eps: x - nf(o[t]["robust"])[eps] for eps, x in nf(e[t]["robust"]).items()}
    sel = a["selection"]
    res = {"method": method, "seed": seed, "report_split": "val", "orig": o, "edited": e, "edit": stats,
           "delta": {"clean": e["strong"]["clean"] - o["strong"]["clean"], "robust_standard": d("standard"), "robust_strong": d("strong")},
           "constraint_clean_drop_ok": (o["strong"]["clean"] - e["strong"]["clean"]) <= sel["max_clean_drop"], "masking_flags": []}
    if extra: res.update(extra)
    return res

def run_name(condition, edit_mode, mode, seed, tag): return f"abl_{condition}_{edit_mode}_{mode}_seed{seed}_{tag}"

def _ckpt_sha(path): return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()[:16]

def run_ablation_session(condition, edit_mode, mode, backend_kind, seed, cfg, splits, device, out_dir=ABL_OUT, tag="r0", allow_real_api=False,
                         ledger_path=None, mock_policy="adaptive", force=False, ckpt_dir=ABL_CKPT, report="val"):
    assert condition in access.CONDITIONS and edit_mode in access.EDIT_MODES and mode in ("oneshot", "feedback")
    out = ROOT / out_dir; _check_out(out); out.mkdir(parents=True, exist_ok=True); name = run_name(condition, edit_mode, mode, seed, tag)
    if (out / f"{name}.json").exists() and not force: raise FileExistsError(f"{name}.json exists; refusing to overwrite (use a new tag)")
    events = open(out / f"{name}.events.jsonl", "w")
    def log(e): events.write(json.dumps({"t": time.time(), **e}, default=str) + "\n"); events.flush()
    ck = ROOT / f"checkpoints/baseline_seed{seed}.pt"; orig, _ = load_checkpoint(ck, cfg, device)
    session = EditSession(orig, splits.dev, cfg, mode, condition, edit_mode)          # dev data only
    real = backend_kind == "openai"
    budget = Budget(cfg, Ledger(ledger_path or ROOT / "results/api_ledger.json", cfg["budget"]["global_cap_usd"]) if real else None)
    backend = OpenAIBackend(cfg, budget, allow_real_api) if real else AblationMock(mode, condition, edit_mode, mock_policy, seed)
    model_id = cfg["llm"]["model"] if real else "mock"
    log({"event": "start", "run": name, "condition": condition, "edit_mode": edit_mode, "mode": mode, "backend": backend.name, "model": model_id,
         "base_url": getattr(backend, "base_url", None), "seed": seed, "tag": tag})
    run = run_agent(backend, session, cfg, log)
    acc = session.access_summary(); log({"event": "end", **run, "usage": budget.summary(), "access": acc}); events.close()
    st = session.store
    if mode == "oneshot": cids = [c for c in st.cands if c != "orig"]; selected = cids[-1] if cids else "orig"; table = None
    else: selected, table = select_candidate(st, splits.val, cfg, [c for c, v in st.cands.items() if v.evals and c != "orig"])     # VAL only
    stats = st.cands[selected].stats if selected != "orig" else None
    traj = [{"cid": c, "parent": v.parent, "dev_eval": v.evals[-1] if v.evals else None, "n_changed": v.stats["n_changed"] if v.stats else 0,
             "patch": v.patch} for c, v in st.cands.items()]
    res = (finalize if report == "test" else finalize_val)(orig, st.model_for(selected), splits, cfg, f"abl_{condition}_{edit_mode}_{mode}", seed, stats,       # test split only if report='test'
                   {"condition": condition, "condition_name": access.CONDITIONS[condition]["name"], "edit_mode": edit_mode, "protocol": mode, "tag": tag,
                    "backend": backend.name, "model": model_id, "selected": selected, "selection_table_val": table, "terminated": run["terminated"],
                    "n_llm_calls": run["turns"], "usage": budget.summary(), "evals_used": session.evals_used, "access": acc, "access_log": session.access_log,
                    "trajectory": traj, "history": session.history, "system_prompt_sha": access.sha(session.system_prompt()),
                    "design": access.design_fingerprint(cfg, {"seed": seed, "baseline_ckpt_sha": _ckpt_sha(ck), "n_dev": len(splits.dev.y), "n_val": len(splits.val.y)}),
                    "is_mock": backend.name == "mock", "status": "MOCK - plumbing only" if backend.name == "mock" else "PRELIMINARY single run"})
    cdir = ROOT / ckpt_dir; cdir.mkdir(parents=True, exist_ok=True)
    for cid, c in st.cands.items():                     # keep every candidate
        if cid != "orig": torch.save({"state_dict": c.sd, "patch": c.patch, "parent": c.parent, "stats": c.stats, "dev_evals": c.evals}, cdir / f"{name}_{cid}.pt")
    torch.save({"state_dict": st.cands[selected].sd, "patch": st.cands[selected].patch}, cdir / f"{name}.pt")
    save_result(res, out, name); return res

# ---- deterministic diagnostics-only heuristic (exact symbolic ops, top activation-shift channels) -------------------------------------------
def heuristic_candidates(diag, k_conv1=6, k_fc=3, alpha=0.15, factor=0.8):
    c1 = topk(diag["conv1"]["rel"], k_conv1); c3 = topk(diag["conv3"]["rel"], k_fc)
    sm = {"transform": "smooth_conv_filters", "layer": "conv1", "filters": c1, "alpha": alpha}
    at = {"transform": "attenuate_fc_inputs", "channels": c3, "factor": factor}
    return {"h_conv1": [sm], "h_fc": [at], "h_both": [sm, at]}, {"conv1": c1, "conv3": c3}

def run_symbolic_heuristic(seed, cfg, splits, device, out_dir=ABL_OUT, tag="h0", force=False, ckpt_dir=ABL_CKPT, report="test", **hp):
    """Same information as condition A (dev-split PGD activation shifts at failure_inspection.eps, standard tier), zero API cost, same candidate
    limits, same VAL selection rule, same test finalisation. Candidates are fixed a priori (not tuned on validation): conv1 only, fc only, both
    (h_both = the mechanism-study heuristic). Primary = h_both; `selected` is what the generic val rule picks among the three."""
    out = ROOT / out_dir; _check_out(out); out.mkdir(parents=True, exist_ok=True); name = f"heur_symbolic_seed{seed}_{tag}"
    if (out / f"{name}.json").exists() and not force: raise FileExistsError(f"{name}.json exists; refusing to overwrite")
    ck = ROOT / f"checkpoints/baseline_seed{seed}.pt"; orig, _ = load_checkpoint(ck, cfg, device)
    acfg = cfg["attack"] if "attack" in cfg else cfg
    diag = shift_diagnostics(orig.eval(), splits.dev, acfg, cfg["failure_inspection"]["eps"])        # dev only
    cands, chosen = heuristic_candidates(diag, **hp)
    store = CandidateStore(orig.eval(), PatchLimits.from_cfg(cfg["patch_limits"]))
    for cid, tr in cands.items():
        store.propose_sd(compile_transforms(tr, store.orig_sd, store.params, store.limits), {"description": cid, "transforms": tr}, "orig")
    names = dict(zip(cands, [c for c in store.cands if c != "orig"]))
    selected, table = select_candidate(store, splits.val, cfg, list(names.values()))
    st = store.cands[selected].stats if selected != "orig" else None
    prim = names["h_both"]
    res = (finalize if report == "test" else finalize_val)(orig, store.model_for(selected), splits, cfg, "heuristic_symbolic", seed, st,
                   {"condition": "H", "condition_name": "diag_heuristic", "edit_mode": "symbolic", "protocol": "deterministic", "tag": tag, "backend": "none", "model": "none",
                    "selected": selected, "selected_name": next((k for k, v in names.items() if v == selected), "orig"), "primary_candidate": prim, "channels": chosen,
                    "selection_table_val": table, "candidate_names": names, "n_llm_calls": 0, "usage": {"calls": 0, "cost_usd": 0.0}, "evals_used": 0,
                    "n_selection_candidates": len(cands), "transforms": cands, "access": {"condition": "H", "info_tags_received": ["activation_shift"], "weight_values_received": False, "activation_shift_received": True},
                    "design": access.design_fingerprint(cfg, {"seed": seed, "baseline_ckpt_sha": _ckpt_sha(ck), "n_dev": len(splits.dev.y), "n_val": len(splits.val.y)}),
                    "is_mock": False, "status": "deterministic baseline"})
    cdir = ROOT / ckpt_dir; cdir.mkdir(parents=True, exist_ok=True)
    for k, cid in names.items(): torch.save({"state_dict": store.cands[cid].sd, "patch": store.cands[cid].patch}, cdir / f"{name}_{k}.pt")
    save_result(res, out, name); return res

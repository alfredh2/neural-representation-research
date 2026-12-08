"""Experiment orchestration: full (test/val) reports for any model. Fresh attacks are generated against EACH model."""
from .evaluate import evaluate_suite, min_eps_summary, masking_checks, autoattack_acc

def full_report(model, splits, cfg, split="test", with_aa=False, min_eps_n=None):
    s = getattr(splits, split); a = cfg["attack"] if "attack" in cfg else cfg
    std = evaluate_suite(model, s.x, s.y, a, "standard", a["eps_sweep"])
    strong = evaluate_suite(model, s.x, s.y, a, "strong", a["eps_sweep"])
    rep = {"split": split, "clean": std["clean"], "standard": std, "strong": strong,
           "min_eps": min_eps_summary(model, s.x, s.y, a, min_eps_n),
           "masking": masking_checks(model, s.x, s.y, a, a["selection"]["eps"], std["robust"], strong["robust"].get(float(a["selection"]["eps"])))}
    if with_aa:
        rep["autoattack"] = {str(a["selection"]["eps"]): autoattack_acc(model, s.x, s.y, a["selection"]["eps"])}
    return rep

# ---------------------------------------------------------------------------------------------------------------------
import copy, json, pathlib, time
import torch
from .config import ROOT
from .models import load_checkpoint
from .evaluate import robust_correct, clean_acc
from .weight_tools import EditSession
from .llm_agent import run_agent
from .llm_client import Budget, Ledger, OpenAIBackend, MockBackend

def _acfg(cfg): return cfg["attack"] if "attack" in cfg else cfg

def objective(model, split, cfg):
    """Validation objective: robust acc at selection eps (fresh attack on `model`) + clean acc."""
    a, s = _acfg(cfg), _acfg(cfg)["selection"]
    return {"clean": clean_acc(model, split.x, split.y),
            "robust": robust_correct(model, split.x, split.y, s["eps"], s["tier"], a).float().mean().item()}

def select_candidate(store, split, cfg, eligible):
    """Documented rule: among `eligible` candidates (+ original) pick max robust acc at sel.eps on VALIDATION data subject to
    clean >= clean(orig) - max_clean_drop. An edit is chosen only if it strictly beats the original; else fall back to 'orig'."""
    s = _acfg(cfg)["selection"]; rows = {}
    for cid in ["orig"] + [c for c in eligible if c != "orig"]:
        rows[cid] = objective(store.model_for(cid), split, cfg)
    base = rows["orig"]; best = "orig"
    for cid, r in rows.items():
        if cid != "orig" and r["clean"] >= base["clean"] - s["max_clean_drop"] and r["robust"] > rows[best]["robust"]: best = cid
    return best, rows

def eval_state(template, sd, splits, cfg, cache_orig=None):
    m = copy.deepcopy(template); m.load_state_dict(sd); return m.eval()

def _orig_reports(model, splits, cfg, seed):
    p = ROOT / f"results/baseline/baseline_seed{seed}.json"
    if p.exists(): test = json.loads(p.read_text())["test"]
    else: test = full_report(model, splits, cfg, "test")
    val = evaluate_suite(model, splits.val.x, splits.val.y, _acfg(cfg), "standard", _acfg(cfg)["eps_sweep"])
    return {"test": test, "val": val}

def finalize(orig_model, edited_model, splits, cfg, method, seed, stats, extra=None):
    """Matched evaluation: FRESH attacks on orig and edited model, same data/seeds/settings. Test set touched only here."""
    o = _orig_reports(orig_model, splits, cfg, seed)
    e = {"test": full_report(edited_model, splits, cfg, "test"),
         "val": evaluate_suite(edited_model, splits.val.x, splits.val.y, _acfg(cfg), "standard", _acfg(cfg)["eps_sweep"])}
    nf = lambda dd: {float(k): v for k, v in dd.items()}      # cached baselines come back from JSON with str keys
    d = lambda k: {eps: v - nf(o["test"][k]["robust"])[eps] for eps, v in nf(e["test"][k]["robust"]).items()}
    sel = _acfg(cfg)["selection"]
    res = {"method": method, "seed": seed, "orig": o, "edited": e,
           "edit": {k: v for k, v in (stats or {}).items()} if stats else None,
           "delta": {"clean": e["test"]["clean"] - o["test"]["clean"], "robust_standard": d("standard"), "robust_strong": d("strong"),
                     "min_eps_median": e["test"]["min_eps"]["median"] - o["test"]["min_eps"]["median"],
                     "min_eps_mean": e["test"]["min_eps"]["mean"] - o["test"]["min_eps"]["mean"]},
           "constraint_clean_drop_ok": (o["test"]["clean"] - e["test"]["clean"]) <= sel["max_clean_drop"],
           "masking_flags": e["test"]["masking"]["flags"]}
    if extra: res.update(extra)
    return res

def save_result(res, out_dir, name):
    out = pathlib.Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    p = out / f"{name}.json"; p.write_text(json.dumps(res, default=float)); return p

def run_llm_session(mode, backend_kind, seed, cfg, splits, device, out_dir, tag="r0", allow_real_api=False, ledger_path=None):
    """One LLM editing attempt. Returns the result dict (also written to out_dir/<mode>_seed<seed>_<tag>.json + events.jsonl)."""
    out = pathlib.Path(out_dir); out.mkdir(parents=True, exist_ok=True); name = f"llm_{mode}_seed{seed}_{tag}"
    events = open(out / f"{name}.events.jsonl", "w")
    def log(e): events.write(json.dumps({"t": time.time(), **e}, default=str) + "\n"); events.flush()
    orig, _ = load_checkpoint(ROOT / f"checkpoints/baseline_seed{seed}.pt", cfg, device)
    session = EditSession(orig, splits.dev, cfg, mode)          # dev data only
    budget = Budget(cfg, Ledger(ledger_path or ROOT / "results/api_ledger.json", cfg["budget"]["global_cap_usd"]) if backend_kind == "openai" else None)
    backend = OpenAIBackend(cfg, budget, allow_real_api) if backend_kind == "openai" else MockBackend(mode, seed)
    log({"event": "start", "mode": mode, "backend": backend.name, "base_url": getattr(backend, "base_url", None), "model": cfg["llm"]["model"] if backend_kind == "openai" else "mock", "seed": seed})
    run = run_agent(backend, session, cfg, log)
    log({"event": "end", **run, "usage": budget.summary()})
    events.close()
    st = session.store
    if mode == "interpret":
        from .interpretability import evaluate_predictions
        res = {"method": "llm_interpret", "seed": seed, "tag": tag, "backend": backend.name, "terminated": run["terminated"], "predictions": session.predictions,
               "usage": budget.summary(), "history": session.history}
        if session.predictions: res["ablation"] = evaluate_predictions(orig, session.predictions, splits, cfg, seed)
        save_result(res, out, name); return res
    if mode == "oneshot": cids = [c for c in st.cands if c != "orig"]; selected = cids[-1] if cids else "orig"; table = None
    else:
        evald = [c for c, v in st.cands.items() if v.evals and c != "orig"]
        selected, table = select_candidate(st, splits.val, cfg, evald)
    edited = st.model_for(selected)
    stats = st.cands[selected].stats if selected != "orig" else None
    traj = [{"cid": c, "parent": v.parent, "dev_eval": v.evals[-1] if v.evals else None, "n_changed": v.stats["n_changed"] if v.stats else 0} for c, v in st.cands.items()]
    res = finalize(orig, edited, splits, cfg, f"llm_{mode}", seed, stats,
                   {"tag": tag, "backend": backend.name, "model": cfg["llm"]["model"] if backend_kind == "openai" else "mock", "selected": selected,
                    "selection_table_val": table, "terminated": run["terminated"], "n_llm_calls": run["turns"], "usage": budget.summary(),
                    "evals_used": session.evals_used, "weight_floats_used": session.floats_used, "trajectory": traj,
                    "patches": {c: v.patch for c, v in st.cands.items() if v.patch}, "history": session.history,
                    "is_mock": backend.name == "mock", "status": "PRELIMINARY single run" if backend.name != "mock" else "MOCK - plumbing only"})
    (ROOT / "checkpoints/edited").mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": st.cands[selected].sd, "patch": st.cands[selected].patch}, ROOT / f"checkpoints/edited/{name}.pt")
    for cid, c in st.cands.items():       # preserve EVERY intermediate candidate
        if cid != "orig": torch.save({"state_dict": c.sd, "patch": c.patch, "parent": c.parent, "stats": c.stats, "dev_evals": c.evals}, ROOT / f"checkpoints/edited/{name}_{cid}.pt")
    save_result(res, out, name); return res

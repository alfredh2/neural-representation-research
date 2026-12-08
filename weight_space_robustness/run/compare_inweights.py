"""Validation-only comparison: unedited model, earlier tool-based Astra pilots, deterministic heuristic H, Stage-1 conditions A/B/C and the tool-free in-context run(s).
All reference checkpoints are RE-MEASURED here with identical code, attack seeds and the validation split (cached in results/inweights/refs_val_seed<k>.json; delete to refresh).
  python -m weight_space_robustness.run.compare_inweights"""
import argparse, glob, json, pathlib
import torch
from weight_space_robustness.config import load_config, device, ROOT
from weight_space_robustness.data import load_splits
from weight_space_robustness.models import load_checkpoint
from weight_space_robustness import inweights_run as R

ap = argparse.ArgumentParser(); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--out", default="results/inweights"); ap.add_argument("--include-mock", action="store_true")
a = ap.parse_args(); cfg = load_config(); dev = device(); out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
E = "checkpoints/edited/"
REFS = [  # key, label, checkpoint, information available to the editor
 ("orig", "original (unedited)", None, "-"),
 ("oneshot", "tool one-shot pilot (Astra)", E + "llm_oneshot_seed0_pilot.pt", "tools; weight slices; DEV failure diagnostics incl. activation-shift ranking; hand-written numeric patch; no eval feedback"),
 ("feedback", "tool feedback pilot (Astra)", E + "llm_feedback_seed0_pilot.pt", "tools; weight slices; DEV diagnostics incl. shift ranking; 4 DEV evals; hand-written numeric patch"),
 ("H", "deterministic heuristic H", E + "ablation/heur_symbolic_seed0_s1h_h_both.pt", "shift ranking only (no LLM); exact symbolic ops"),
 ("A", "Stage-1 A diagnostics-only (Astra)", E + "ablation/abl_A_symbolic_feedback_seed0_s1.pt", "tools; diagnostics + shift ranking; no weights; 4 DEV evals; symbolic ops"),
 ("B", "Stage-1 B weights-only (Astra)", E + "ablation/abl_B_symbolic_feedback_seed0_s1.pt", "tools; weights; no shift ranking; 4 DEV evals; symbolic ops"),
 ("C", "Stage-1 C weights+diag (Astra)", E + "ablation/abl_C_symbolic_feedback_seed0_s1.pt", "tools; weights + shift ranking; 4 DEV evals; symbolic ops"),
]
cache = out / f"refs_val_seed{a.seed}.json"
refs = json.loads(cache.read_text()) if cache.exists() else {}
splits = None
for key, label, ckpt, info in REFS:
    if key in refs or (ckpt and not (ROOT / ckpt).exists()): continue
    splits = splits or load_splits(cfg, dev)
    m, _ = load_checkpoint(ROOT / (ckpt or f"checkpoints/baseline_seed{a.seed}.pt"), cfg, dev)
    refs[key] = {"label": label, "info": info, "ckpt": ckpt, "eval": R.val_eval(m, splits.val, cfg), "n_changed": None}
    print("evaluated", key, flush=True); cache.write_text(json.dumps(refs, default=float))
o = refs["orig"]["eval"]
runs = []
for p in sorted(glob.glob(str(out / f"inweights_seed{a.seed}_*.json"))):
    if p.endswith(("prompt.json",)) or "refs_val" in p: continue
    r = json.loads(pathlib.Path(p).read_text())
    if r.get("is_mock") and not a.include_mock: continue
    runs.append(r)
nf = lambda d: {float(k): v for k, v in d.items()}
def row(label, ev, info, n_changed, l2, usd):
    d = R.deltas(o, ev); s = d["robust_strong"]
    return (f"| {label} | {d['clean']*100:+.2f} | {s[0.025]*100:+.2f} | {s[0.05]*100:+.2f} | {s[0.1]*100:+.2f} | {ev['min_eps']['median']:.4f} ({d['min_eps_median']:+.4f}) | {n_changed} | {l2} | {usd} | {info} |")
L = ["# In-context (tool-free) weight editing vs earlier conditions", "",
     "VALIDATION split only (the held-out test split is not used). Strong PGD (100 steps x 5 restarts, CE+margin), fresh attack per model, identical seeds. Deltas are percentage points vs the unedited model; "
     "min-eps = median attack-based minimum successful L-inf perturbation (upper bound, not certified; first %d val images). " % o["min_eps"]["n"],
     "**Information access differs sharply:** every earlier Astra row had tools and DEV-split adversarial diagnostics (activation-shift rankings); the in-context row had only the raw numbers. "
     "Earlier rows were selected on this same validation split (optimistic); the in-context edit was NOT tuned on it, so it is not subject to that selection bias. n = 1 per row: exploratory, no significance claims.", "",
     "| model | Δclean | Δrob@0.025 | Δrob@0.05 | Δrob@0.10 | min-eps median (Δ) | weights changed | L2 | API $ | information available |", "|" + "---|" * 10]
ncs = {"oneshot": 36, "feedback": 324}
for key, label, ckpt, info in REFS:
    if key not in refs: continue
    ev = refs[key]["eval"]
    if key == "orig": L.append(f"| {label} | 0 | 0 | 0 | 0 | {ev['min_eps']['median']:.4f} | 0 | 0 | - | {info} |"); continue
    sd = torch.load(ROOT / ckpt, map_location="cpu")["state_dict"]; sd0 = torch.load(ROOT / f"checkpoints/baseline_seed{a.seed}.pt", map_location="cpu")["state_dict"]
    diff = [(sd[k] - sd0[k]).double() for k in sd0 if k in sd and sd[k].dtype.is_floating_point]
    nc = sum(int((d != 0).sum()) for d in diff); l2 = sum((d ** 2).sum() for d in diff).sqrt().item()
    usd = {"oneshot": "0.229", "feedback": "0.507", "A": "0.198", "B": "0.217", "C": "0.238", "H": "0"}.get(key, "?")
    L.append(row(label, ev, info, nc, f"{l2:.3f}", usd))
for r in runs:
    lab = f"**in-context, tool-free ({r['tag']})**" + (" [MOCK]" if r.get("is_mock") else "")
    v = r.get("variant", "real")
    info = {"real": "ALL 16,938 true weights in the prompt", "shuffled": "CONTROL: all 16,938 values in the prompt but randomly PERMUTED within each tensor (patch applied to the true checkpoint)",
            "noweights": "CONTROL: architecture + tensor shapes only, NO weight values"}[v] + "; no tools, no diagnostics, no data, no feedback; one answer; strictly validated patch"
    if r["status"] == "applied" and "edited_eval" in r:
        L.append(row(lab, r["edited_eval"], info, r["edit"]["n_changed"], f"{r['edit']['l2']:.3f}", f"{r['usage'].get('cost_usd', r.get('cost_usd', 0)):.3f}"))
    else: L.append(f"| {lab} | - | - | - | - | - | - | - | {r.get('cost_usd', 0):.3f} | **{r['status']}**: {str(r.get('failure'))[:160]} |")
if not runs: L.append("| in-context, tool-free | _not run yet_ | | | | | | | | |")
for r in runs:
    L += ["", f"### {r['tag']}: protocol facts", f"- status {r['status']}; model {r['model']}; effort {r['reasoning_effort']}; base_url {r['base_url']}; calls {r['n_llm_calls']}; tools offered {r['tools_offered']}",
          f"- prompt: {r['n_params_in_prompt']:,} parameters, est. {r['est_input_tokens']:,} input tokens ({r['token_method']}); actual input {r.get('actual_input_tokens')}, output {r.get('actual_output_tokens')} (reasoning {r.get('actual_reasoning_tokens')}); cost ${r.get('cost_usd', 0):.4f}",
          f"- clean-drop constraint satisfied (val): {r.get('constraint_clean_drop_ok')}"]
(out / "comparison.md").write_text("\n".join(L) + "\n"); print("\n".join(L))

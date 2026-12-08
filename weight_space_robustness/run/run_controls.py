"""Controls matched to a reference LLM edit (per-tensor count & L2), plus adversarial fine-tuning and black-box search references.
  python -m weight_space_robustness.run.run_controls --seed 0 --match results/llm/llm_oneshot_seed0_pilot.json
Without --match a clearly-labelled DEFAULT reference (conv3+fc, ~3% of params) is used."""
import argparse, json, time
from weight_space_robustness.config import load_config, device, ROOT
from weight_space_robustness.data import load_splits
from weight_space_robustness.models import load_checkpoint
from weight_space_robustness.patching import edit_stats
from weight_space_robustness.experiments import finalize, save_result, eval_state
from weight_space_robustness.baselines import random_matched, heuristic, HEURISTICS, adv_finetune, blackbox_search

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--match"); ap.add_argument("--n-random", type=int, default=5)
ap.add_argument("--bb-seeds", type=int, default=3); ap.add_argument("--bb-evals", type=int); ap.add_argument("--only", nargs="*", help="random heuristics adv_ft blackbox")
ap.add_argument("--out", default="results/controls"); ap.add_argument("--force", action="store_true")
a = ap.parse_args(); cfg = load_config(); dev = device(); sp = load_splits(cfg, dev)
orig, _ = load_checkpoint(ROOT / f"checkpoints/baseline_seed{a.seed}.pt", cfg, dev); sd0 = {k: v.detach().clone() for k, v in orig.state_dict().items()}
params = {n for n, _ in orig.named_parameters()}; out = ROOT / a.out; out.mkdir(parents=True, exist_ok=True)
if a.match:
    ref = json.loads((ROOT / a.match).read_text())["edit"]; ref_name = a.match
else:   # default reference: attenuate 8 conv3 filters 10% + small fc change, computed on this checkpoint
    new = {k: v.clone() for k, v in sd0.items()}; new["conv3.weight"][:8] *= 0.9; new["fc.weight"][:, :64] *= 0.97
    ref = edit_stats(sd0, new, params); ref_name = "DEFAULT reference (not an LLM edit)"
print("matching:", ref_name, "n_changed", ref["n_changed"], "l2", round(ref["l2"], 4))
want = lambda k: not a.only or k in a.only
def run(name, sd, extra=None):
    p = out / f"{name}_seed{a.seed}.json"
    if p.exists() and not a.force: print("skip", name); return
    t = time.time(); m = eval_state(orig, sd, sp, cfg); st = edit_stats(sd0, sd, params)
    res = finalize(orig, m, sp, cfg, name, a.seed, st, {"matched_to": ref_name, **(extra or {})}); save_result(res, out, p.stem)
    d = res["delta"]; print(f"{name:34s} dClean {d['clean']:+.4f} dRob@.05 strong {d['robust_strong'][0.05]:+.4f}  nchg {st['n_changed']}  ({time.time()-t:.0f}s)")
if want("random"):
    for i in range(a.n_random): run(f"random_matched_r{i}", random_matched(sd0, ref, 1000 + i))
if want("heuristics"):
    for h in HEURISTICS: run(f"heuristic_{h}", heuristic(h, sd0, a.seed, 0.1, None if h == "uniform_logit_scale" else ref["l2"]))
if want("adv_ft"): run("adv_finetune", adv_finetune(orig, sp.train, cfg, a.seed), {"uses_gradients": True, "note": "reference only"})
if want("blackbox"):
    for i in range(a.bb_seeds):
        sd, traj = blackbox_search(orig, sp.dev, cfg, 500 + i, a.bb_evals or cfg["budget"]["max_evals"] * 2)
        run(f"blackbox_search_r{i}", sd, {"trajectory": traj})

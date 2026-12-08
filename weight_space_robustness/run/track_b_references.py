"""Track B local references (NO API; dev for diagnostics, val for evaluation; test never loaded): generic smoothing, diagnostic- and weight-statistic heuristics, matched-random edits, attack-noise floor.
All evaluated with the SAME matched standard-tier PGD on the validation split, paired with the original.   python -m weight_space_robustness.run.track_b_references [--n-random 20]"""
import argparse, json, time
import numpy as np
from weight_space_robustness.config import load_config, device, ROOT
from weight_space_robustness.data import load_splits
from weight_space_robustness.large_session import large_cfg
from weight_space_robustness.experiments import _acfg
from weight_space_robustness.mechanism import Measurer
from weight_space_robustness.patching import PatchLimits
from weight_space_robustness import track_b as TB
ap = argparse.ArgumentParser(); ap.add_argument("--n-random", type=int, default=20); a = ap.parse_args()
cfg = large_cfg(load_config()); dev = device(); S = load_splits(cfg, dev); A = _acfg(cfg); orig, ck = TB.load_large(cfg, dev); sd0 = {k: v.detach().clone() for k, v in orig.state_dict().items()}
params = {n for n, _ in orig.named_parameters()}; lim = PatchLimits.from_cfg(cfg["patch_limits"]); t0 = time.time()
M = Measurer(orig, S.val, A, "standard", TB.EPS); R = {"n_val": len(S.val.y), "orig": {"clean": float(M.base["clean"].mean()), **{str(e): float(M.base[e].mean()) for e in TB.EPS}}, "eps": list(TB.EPS), "primary_eps": TB.PRIMARY}
def show(n, r): p = r["paired"]; print(f"{n:34s} clean {p['clean']['delta_pp']:+6.2f}  rob025 {p['0.025']['delta_pp']:+6.2f} [{p['0.025']['ci95_pp'][0]:+.2f},{p['0.025']['ci95_pp'][1]:+.2f}]  rob05 {p['0.05']['delta_pp']:+6.2f}  ok={r['clean_constraint_ok']}  {time.time()-t0:.0f}s", flush=True)
def ev(name, tr):
    r = TB.paired_report(M, TB.apply_transforms(sd0, tr, params, lim), name, transforms=tr); r.pop("rel_l2", None); show(name, r); return r
R["deterministic"] = {}
refs = {"smooth_conv1_all_a0.05": TB.smooth_all("conv1", 0.05), "smooth_conv1_all_a0.10": TB.smooth_all("conv1", 0.10)}
dh, dsel = TB.diag_heuristic(orig, S.dev, A, cfg["failure_inspection"]["eps"]); wh, wsel = TB.weight_heuristic(sd0); refs.update(dh); refs.update(wh); R["selected_channels"] = {"diag": dsel, "wstat": wsel}
for n, tr in refs.items(): R["deterministic"][n] = ev(n, tr)
R["matched_random"] = {}
for base in ("diag_h_both", "wstat_h_both", "diag_h_conv1", "wstat_h_conv1"):
    rows = []
    for s in range(a.n_random):
        tr = TB.matched_random(refs[base], np.random.default_rng(1000 + s)); r = TB.paired_report(M, TB.apply_transforms(sd0, tr, params, lim), f"rand_{base}_{s}"); rows.append({"seed": s, "d_clean_pp": 100 * r["d_clean"], **{f"d_rob{str(e).replace('0.','')}_pp": 100 * r["d_robust"][str(e)] for e in TB.EPS}})
    arr = {k: np.array([x[k] for x in rows]) for k in rows[0] if k != "seed"}; R["matched_random"][base] = {"n": a.n_random, "rows": rows, **{k: {"mean": float(v.mean()), "sd": float(v.std(ddof=1)), "min": float(v.min()), "max": float(v.max())} for k, v in arr.items()}}
    print(f"matched random of {base}: " + "  ".join(f"{k} {v.mean():+.2f}±{v.std(ddof=1):.2f}" for k, v in arr.items()), flush=True)
R["attack_noise_floor"] = {}
for sh in (1, 2, 3):
    M2 = Measurer(orig, S.val, A, "standard", TB.EPS, seed_shift=sh); R["attack_noise_floor"][f"attack_seed+{sh}"] = {"d_clean_pp": 100 * float(M2.base["clean"].mean() - M.base["clean"].mean()), **{str(e): 100 * float(M2.base[e].mean() - M.base[e].mean()) for e in TB.EPS}}
print("attack-noise floor (original model, different attack seed):", R["attack_noise_floor"])
(ROOT / "results/track_b/references.json").write_text(json.dumps(R, default=float)); print("wrote results/track_b/references.json")

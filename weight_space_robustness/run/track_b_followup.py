"""LOCAL-ONLY post-hoc diagnostic: is condition B's selective conv1 smoothing (+1.04 pp at eps 0.05) a weight-dependent effect or a generic high-frequency-smoothing heuristic?
No API calls. Validation split only (test never loaded). All interventions below are PRE-SPECIFIED from weight statistics alone (nothing tuned on validation results).
Evaluation: matched fresh PGD, paired with the original, strong tier (100 steps x 5 restarts, CE + margin) AND standard tier, several attack seeds for deterministic edits; 100+ matched-random 16-filter selections.
  python -m weight_space_robustness.run.track_b_followup [--seeds 5] [--n-random 100]  -> results/track_b/followup_b_eps05.json (+ .npz of per-sample deltas)"""
import argparse, json, time
import numpy as np
from weight_space_robustness.config import load_config, device, ROOT
from weight_space_robustness.data import load_splits
from weight_space_robustness.large_session import large_cfg
from weight_space_robustness.experiments import _acfg
from weight_space_robustness.mechanism import Measurer, lap_planes
from weight_space_robustness.patching import PatchLimits
from weight_space_robustness import track_b as TB
ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--n-random", type=int, default=100); ap.add_argument("--boot", type=int, default=2000); a = ap.parse_args()
cfg = large_cfg(load_config()); dev = device(); S = load_splits(cfg, dev); A = _acfg(cfg); orig, _ = TB.load_large(cfg, dev); sd0 = {k: v.detach().clone() for k, v in orig.state_dict().items()}
params = {n for n, _ in orig.named_parameters()}; lim = PatchLimits.from_cfg(cfg["patch_limits"]); t0 = time.time(); KEYS = ["clean", 0.025, 0.05]
W = sd0["conv1.weight"].double(); K = W.reshape(64, -1, 9); hf_abs = lap_planes(W).reshape_as(K).norm(dim=(1, 2)).cpu().numpy(); hf_rel = hf_abs / (K.norm(dim=(1, 2)).cpu().numpy() + 1e-9); l2 = W.flatten(1).norm(dim=1).cpu().numpy()
rank = lambda v, k, top=True: sorted((np.argsort(-v) if top else np.argsort(v))[:k].tolist())
B_exact = json.loads((ROOT / "results/track_b/sessions/tb_B_robust_p1.json").read_text())["patch"]["transforms"][0]["filters"]
sm = lambda f, al: [{"transform": "smooth_conv_filters", "layer": "conv1", "filters": sorted(int(i) for i in f), "alpha": float(al)}]
def rel_l2(tr): new = TB.apply_transforms(sd0, tr, params, lim); return float((new["conv1.weight"] - sd0["conv1.weight"]).norm() / sd0["conv1.weight"].norm())
# alpha such that all-64 smoothing has the SAME conv1 relative L2 as B's edit (strength matched by total weight change)
unit = rel_l2(sm(range(64), 1.0)) if False else None
r05 = rel_l2(sm(range(64), 0.05)); rB = rel_l2(sm(B_exact, 0.06)); a_match = round(0.05 * rB / r05, 4)
E = {  # deterministic, pre-specified
 "B_exact_a0.06": sm(B_exact, 0.06), "hf_rel_top16_a0.06": sm(rank(hf_rel, 16), 0.06), "hf_abs_top16_a0.06": sm(rank(hf_abs, 16), 0.06), "hf_rel_bottom16_a0.06": sm(rank(hf_rel, 16, False), 0.06),
 "l2_top16_a0.06": sm(rank(l2, 16), 0.06), "l2_bottom16_a0.06": sm(rank(l2, 16, False), 0.06),
 "hf_rel_top8_a0.06": sm(rank(hf_rel, 8), 0.06), "hf_rel_top32_a0.06": sm(rank(hf_rel, 32), 0.06), "hf_rel_top48_a0.06": sm(rank(hf_rel, 48), 0.06),
 "B_exact_a0.03": sm(B_exact, 0.03), "B_exact_a0.10": sm(B_exact, 0.10), "B_exact_a0.15": sm(B_exact, 0.15),
 **{f"all64_a{al}": sm(range(64), al) for al in (0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12)}, f"all64_a{a_match}_L2matchedToB": sm(range(64), a_match)}
info = {"B_filters": B_exact, "hf_rel_top16": rank(hf_rel, 16), "hf_abs_top16": rank(hf_abs, 16), "l2_top16": rank(l2, 16), "overlap_B_with": {k: len(set(B_exact) & set(rank(v, 16))) for k, v in (("hf_rel", hf_rel), ("hf_abs", hf_abs), ("l2", l2))},
        "rel_l2_conv1": {n: rel_l2(t) for n, t in E.items()}, "alpha_L2matched_all64": a_match}
print("overlap of B's 16 filters with top-16 by:", info["overlap_B_with"], "| L2-matched all-64 alpha", a_match, flush=True)
Ms = {(t, s): Measurer(orig, S.val, A, t, TB.EPS, seed_shift=s) for t in ("strong", "standard") for s in range(a.seeds)}; print(f"orig masks for {len(Ms)} (tier, seed) pairs: {time.time()-t0:.0f}s", flush=True)
D = {}      # D[edit][tier][key] = per-sample mean over seeds of (edited correct - orig correct)
per_seed = {}
for name, tr in E.items():
    sd = TB.apply_transforms(sd0, tr, params, lim); D[name] = {}; per_seed[name] = {}
    for t in ("strong", "standard"):
        arr = {k: [] for k in KEYS}
        for s in range(a.seeds):
            M = Ms[(t, s)]; M("e", sd); m = M.last_masks
            for k in KEYS: arr[k].append(m[k].astype(np.float32) - M.base[k].astype(np.float32))
        D[name][t] = {k: np.mean(arr[k], 0) for k in KEYS}; per_seed[name][t] = {str(k): [100 * float(x.mean()) for x in arr[k]] for k in KEYS}
    p = per_seed[name]["strong"]; print(f"{name:34s} strong: clean {np.mean(p['clean']):+.2f} r025 {np.mean(p['0.025']):+.2f} r05 {np.mean(p['0.05']):+.2f} (seed sd {np.std(p['0.05'], ddof=1):.2f}) | std r05 {np.mean(per_seed[name]['standard']['0.05']):+.2f}  {time.time()-t0:.0f}s", flush=True)
rng = np.random.default_rng(0); idx = [rng.integers(0, 5000, 5000) for _ in range(a.boot)]
def ci(d): bs = np.array([d[i].mean() for i in idx]) * 100; return float(d.mean() * 100), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
R = {"info": info, "seeds": a.seeds, "n_val": 5000, "edits": {}, "pairwise_vs_B": {}}
for name in E:
    R["edits"][name] = {t: {str(k): {"mean_pp": ci(D[name][t][k])[0], "ci95_pp": ci(D[name][t][k])[1:], "per_seed_pp": per_seed[name][t][str(k)]} for k in KEYS} for t in ("strong", "standard")}
for name in E:
    if name == "B_exact_a0.06": continue
    R["pairwise_vs_B"][name] = {t: {str(k): dict(zip(("diff_pp", "lo", "hi"), ci(D["B_exact_a0.06"][t][k] - D[name][t][k]))) for k in KEYS} for t in ("strong", "standard")}
# matched random: 16 filters, alpha 0.06 (same number and strength as B), seed-0 attacks, strong + standard
rows = []
for i in range(a.n_random):
    f = np.random.default_rng(7000 + i).choice(64, 16, replace=False); tr = sm(f, 0.06); sd = TB.apply_transforms(sd0, tr, params, lim); row = {"i": i, "rel_l2": rel_l2(tr), "filters": sorted(int(x) for x in f)}
    for t in ("strong", "standard"):
        M = Ms[(t, 0)]; M("r", sd); m = M.last_masks; row[t] = {str(k): 100 * float(m[k].mean() - M.base[k].mean()) for k in KEYS}
    rows.append(row)
    if (i + 1) % 20 == 0: print(f"random {i+1}/{a.n_random} {time.time()-t0:.0f}s", flush=True)
R["random16_a0.06"] = rows
def pct(t, k, v): x = np.array([r[t][k] for r in rows]); return {"mean": float(x.mean()), "sd": float(x.std(ddof=1)), "min": float(x.min()), "max": float(x.max()), "frac_random_ge": float((x >= v).mean())}
R["random_summary"] = {t: {k: {"B_seed0": R["edits"]["B_exact_a0.06"][t][k]["per_seed_pp"][0], **pct(t, k, R["edits"]["B_exact_a0.06"][t][k]["per_seed_pp"][0]), "hf_rel_top16_seed0": R["edits"]["hf_rel_top16_a0.06"][t][k]["per_seed_pp"][0], "frac_random_ge_hf_rel_top16": pct(t, k, R["edits"]["hf_rel_top16_a0.06"][t][k]["per_seed_pp"][0])["frac_random_ge"]} for k in ("clean", "0.025", "0.05")} for t in ("strong", "standard")}
x = np.array([r["rel_l2"] for r in rows]); R["random_corr_with_rel_l2"] = {t: {k: float(np.corrcoef(x, [r[t][k] for r in rows])[0, 1]) for k in ("0.025", "0.05")} for t in ("strong", "standard")}
(ROOT / "results/track_b/followup_b_eps05.json").write_text(json.dumps(R, default=float)); np.savez_compressed(ROOT / "results/track_b/followup_b_eps05_deltas.npz", **{f"{n}|{t}|{k}": D[n][t][k] for n in D for t in D[n] for k in KEYS})
print("wrote results/track_b/followup_b_eps05.json", f"{time.time()-t0:.0f}s")

"""PROSPECTIVE local-only replication on an independently trained checkpoint. No API calls; validation only (test never loaded).
  python -m weight_space_robustness.run.track_b_replication --ckpt checkpoints/large_cnn_seed1.pt --tag seed1"""
import argparse, json, time
import numpy as np
from weight_space_robustness.config import load_config, device, ROOT
from weight_space_robustness.data import load_splits
from weight_space_robustness.large_session import large_cfg
from weight_space_robustness.experiments import _acfg
from weight_space_robustness.mechanism import Measurer, lap_planes
from weight_space_robustness.patching import PatchLimits
from weight_space_robustness import track_b as TB
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt", default="checkpoints/large_cnn_seed1.pt"); ap.add_argument("--tag", default="seed1"); ap.add_argument("--seeds", type=int, default=5); ap.add_argument("--n-random", type=int, default=100); ap.add_argument("--boot", type=int, default=2000); a = ap.parse_args()
cfg = large_cfg(load_config()); dev = device(); S = load_splits(cfg, dev); A = _acfg(cfg); orig, ck = TB.load_large(cfg, dev, a.ckpt); sd0 = {k: v.detach().clone() for k, v in orig.state_dict().items()}
params = {n for n, _ in orig.named_parameters()}; lim = PatchLimits.from_cfg(cfg["patch_limits"]); t0 = time.time(); KEYS = ["clean", 0.025, 0.05]
W = sd0["conv1.weight"].double(); K = W.reshape(64, -1, 9); hf_abs = lap_planes(W).reshape_as(K).norm(dim=(1, 2)).cpu().numpy(); hf_rel = hf_abs / (K.norm(dim=(1, 2)).cpu().numpy() + 1e-9)
rank = lambda v, k: sorted(np.argsort(-v)[:k].tolist())
sm = lambda f, al: [{"transform": "smooth_conv_filters", "layer": "conv1", "filters": sorted(int(i) for i in f), "alpha": float(al)}]
def rel_l2(tr): new = TB.apply_transforms(sd0, tr, params, lim); return float((new["conv1.weight"] - sd0["conv1.weight"]).norm() / sd0["conv1.weight"].norm())
E = {"hf_abs_top16_a0.06": sm(rank(hf_abs, 16), 0.06), "hf_rel_top16_a0.06": sm(rank(hf_rel, 16), 0.06), "hf_rel_top32_a0.06": sm(rank(hf_rel, 32), 0.06), "all64_a0.05": sm(range(64), 0.05), "all64_a0.10": sm(range(64), 0.10)}
info = {"ckpt": a.ckpt, "ckpt_metrics": ck.get("metrics"), "filters": {"hf_abs_top16": rank(hf_abs, 16), "hf_rel_top16": rank(hf_rel, 16), "hf_rel_top32": rank(hf_rel, 32)},
        "overlap_hf_abs16_hf_rel16": len(set(rank(hf_abs, 16)) & set(rank(hf_rel, 16))), "rel_l2_conv1": {n: rel_l2(t) for n, t in E.items()}}
print(json.dumps(info["filters"]), "overlap abs/rel16", info["overlap_hf_abs16_hf_rel16"], flush=True)
Ms = {s: Measurer(orig, S.val, A, "strong", TB.EPS, seed_shift=s) for s in range(a.seeds)}
base = {k: float(np.mean([Ms[s].base[k].mean() for s in range(a.seeds)]) * 100) for k in KEYS}; info["baseline_pct_strong_mean_over_seeds"] = {str(k): v for k, v in base.items()}; print("baseline (orig) %:", info["baseline_pct_strong_mean_over_seeds"], f"{time.time()-t0:.0f}s", flush=True)
D, per_seed = {}, {}
for name, tr in E.items():
    sd = TB.apply_transforms(sd0, tr, params, lim); arr = {k: [] for k in KEYS}
    for s in range(a.seeds):
        M = Ms[s]; M("e", sd); m = M.last_masks
        for k in KEYS: arr[k].append(m[k].astype(np.float32) - M.base[k].astype(np.float32))
    D[name] = {k: np.mean(arr[k], 0) for k in KEYS}; per_seed[name] = {str(k): [100 * float(x.mean()) for x in arr[k]] for k in KEYS}
    p = per_seed[name]; print(f"{name:22s} clean {np.mean(p['clean']):+.2f} r025 {np.mean(p['0.025']):+.2f} r05 {np.mean(p['0.05']):+.2f} (seed sd {np.std(p['0.05'], ddof=1):.2f}) {time.time()-t0:.0f}s", flush=True)
D["none"] = {k: np.zeros_like(D["all64_a0.05"][k]) for k in KEYS}
rng = np.random.default_rng(0); idx = [rng.integers(0, len(D["none"]["clean"]), len(D["none"]["clean"])) for _ in range(a.boot)]
def ci(d): bs = np.array([d[i].mean() for i in idx]) * 100; return float(d.mean() * 100), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
R = {"info": info, "seeds": a.seeds, "n_val": int(len(D["none"]["clean"])), "edits": {}, "pairwise": {}}
for n in E: R["edits"][n] = {str(k): {"mean_pp": ci(D[n][k])[0], "ci95_pp": ci(D[n][k])[1:], "per_seed_pp": per_seed[n][str(k)]} for k in KEYS}
for n in ("hf_abs_top16_a0.06", "hf_rel_top16_a0.06", "hf_rel_top32_a0.06"):
    for g in ("all64_a0.05", "all64_a0.10"): R["pairwise"][f"{n} - {g}"] = {str(k): dict(zip(("diff_pp", "lo", "hi"), ci(D[n][k] - D[g][k]))) for k in KEYS}
for x, y in (("hf_abs_top16_a0.06", "hf_rel_top16_a0.06"), ("hf_rel_top32_a0.06", "hf_rel_top16_a0.06")): R["pairwise"][f"{x} - {y}"] = {str(k): dict(zip(("diff_pp", "lo", "hi"), ci(D[x][k] - D[y][k]))) for k in KEYS}
rand = {}
for nf, base_seed in ((16, 7000), (32, 8000)):
    rows = []
    for i in range(a.n_random):
        f = np.random.default_rng(base_seed + i).choice(64, nf, replace=False); tr = sm(f, 0.06); sd = TB.apply_transforms(sd0, tr, params, lim); M = Ms[0]; M("r", sd); m = M.last_masks
        rows.append({"i": i, "rel_l2": rel_l2(tr), "filters": sorted(int(x) for x in f), **{str(k): 100 * float(m[k].mean() - M.base[k].mean()) for k in KEYS}})
        if (i + 1) % 25 == 0: print(f"random{nf} {i+1}/{a.n_random} {time.time()-t0:.0f}s", flush=True)
    rand[nf] = rows
R["random"] = {str(nf): rows for nf, rows in rand.items()}
cmp = {"hf_abs_top16_a0.06": 16, "hf_rel_top16_a0.06": 16, "hf_rel_top32_a0.06": 32}; R["random_summary"] = {}
for n, nf in cmp.items():
    R["random_summary"][n] = {}
    for k in ("clean", "0.025", "0.05"):
        x = np.array([r[k] for r in rand[nf]]); v = R["edits"][n][k]["per_seed_pp"][0]
        R["random_summary"][n][k] = {"edit_seed0": v, "random_mean": float(x.mean()), "random_sd": float(x.std(ddof=1)), "random_max": float(x.max()), "frac_random_ge_edit": float((x >= v).mean())}
crit = {}
for n in cmp:
    e = R["edits"][n]["0.05"]; r1 = e["ci95_pp"][0] > 0; r2 = {g: R["pairwise"][f"{n} - {g}"]["0.05"]["lo"] > 0 for g in ("all64_a0.05", "all64_a0.10")}; r3 = R["random_summary"][n]["0.05"]["frac_random_ge_edit"] <= 0.05
    crit[n] = {"R1_ci_lo_gt0": bool(r1), "R2_beats_generic": {k: bool(v) for k, v in r2.items()}, "R3_beats_random_95pct": bool(r3), "replicates": bool(r1 and all(r2.values()) and r3)}
R["criteria"] = crit; print(json.dumps(crit, indent=1))
out = ROOT / "results/track_b_replication"; (out / f"replication_{a.tag}.json").write_text(json.dumps(R, default=float)); np.savez_compressed(out / f"replication_{a.tag}_deltas.npz", **{f"{n}|{k}": D[n][k] for n in D for k in KEYS})
print("wrote", out / f"replication_{a.tag}.json", f"{time.time()-t0:.0f}s")

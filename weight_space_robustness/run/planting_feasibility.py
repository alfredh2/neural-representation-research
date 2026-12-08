"""LOCAL-ONLY feasibility study for a planted-vulnerability benchmark. No API, no LLM, no test split (train for design statistics, dev for screening, val for confirmation).
  python -m weight_space_robustness.run.planting_feasibility --stage screen   # candidates + detectability (dev)
  python -m weight_space_robustness.run.planting_feasibility --stage all      # + finalists: val confirmation, reversal, localisation, decoys, generic repairs, noise controls
Outputs -> results/planting_feasibility/ ; the PRIVATE manifest (exact planted parameters) is manifest_PRIVATE.json and must never enter an LLM prompt."""
import argparse, json, sys, time
import torch
from weight_space_robustness.config import load_config, device, ROOT
from weight_space_robustness.data import load_splits
from weight_space_robustness.models import load_checkpoint, build_model
from weight_space_robustness.evaluate import robust_correct, clean_correct
from weight_space_robustness.mechanism import lap_planes
from weight_space_robustness import planting as P

OUT = ROOT / "results/planting_feasibility"; CK = ROOT / "checkpoints/planting_feasibility"
ap = argparse.ArgumentParser(); ap.add_argument("--stage", default="all"); a = ap.parse_args()
OUT.mkdir(parents=True, exist_ok=True); CK.mkdir(parents=True, exist_ok=True)
cfg = load_config(); dev = device(); splits = load_splits(cfg, dev); A = cfg["attack"] if "attack" in cfg else cfg
orig, _ = load_checkpoint(ROOT / "checkpoints/baseline_seed0.pt", cfg, dev); orig.eval()
sd0 = {k: v.detach().cpu().clone() for k, v in orig.state_dict().items()}
EPS = (0.025, 0.05)
def mk(sd): m = build_model(cfg).to(dev); m.load_state_dict({k: v.to(dev) for k, v in sd.items()}); return m.eval()
def ev_dev(sd):
    s = splits.dev; m = mk(sd); r = {"clean": clean_correct(m, s.x, s.y).float().mean().item()}
    for e in EPS: r[str(e)] = robust_correct(m, s.x, s.y, e, "standard", A).float().mean().item()
    return r
def ev_val(sd):
    m = mk(sd); s = splits.val; r = {"clean": clean_correct(m, s.x, s.y).float().mean().item()}
    for e in (0.025, 0.05, 0.10): r[str(e)] = robust_correct(m, s.x, s.y, e, "strong", A).float().mean().item()
    return r
def dd(r, b): return {k: round((r[k] - b[k]) * 100, 2) for k in r}
t0 = time.time(); B = ev_dev(sd0); print("orig dev", {k: round(v * 100, 2) for k, v in B.items()}, flush=True)

# ---- design-time statistics (TRAIN subset only) -------------------------------------------------------------------------------------------------------------
feats = P.pooled_features(orig, splits.train.x[:10000]); pairs_all = P.find_pairs(feats, 24, min_corr=0.85)
imp = []
for c in range(16):
    s = P.clone(sd0); s["conv1.weight"][c] = 0; s["conv1.bias"][c] = 0; imp.append(B["clean"] - ev_dev(s)["clean"])
order_imp = torch.tensor(imp).argsort(descending=True).tolist(); least_imp = order_imp[::-1]
fm = feats.mean(0).cpu(); dormant = fm.argsort()[:12].tolist(); x_ref = splits.train.x[:2000]
print("least-important conv1 channels:", least_imp[:4], "| dormant-ish fc features:", dormant[:6], flush=True)

cands = {}
rng = torch.Generator().manual_seed(0); rand_f = torch.randperm(16, generator=rng).tolist()
# --- round 1 (pre-specified): additive / norm-matched HF filters ; cancelling conv3->fc pairs
for sel_name, order in (("top-importance", order_imp), ("random", rand_f)):
    for n in (1, 2, 4):
        for beta in (0.5, 1.0, 2.0): cands[f"hf_add_{sel_name}_n{n}_b{beta}"] = P.plant_hf(sd0, order[:n], beta, "add")
        for g in (0.7, 0.9):
            if n >= 2: cands[f"hf_match_{sel_name}_n{n}_g{g}"] = P.plant_hf(sd0, order[:n], 0, "match", g)
for np_ in (2, 4, 8):
    for sc in (1.0, 2.0, 4.0):
        for sd_ in (0, 1): cands[f"fc_pairs{np_}_s{sc}_seed{sd_}"] = P.plant_fc(sd0, pairs_all[:np_], sc, sd_)
ROUND1 = set(cands)
# --- round 2 (POST-HOC, added after round 1 failed the pre-specified damage criterion): trigger channel (silent on clean, switched on by pixel-scale checkerboard) and dormant fc
for c in least_imp[:3]:
    for amp in (6.0, 10.0):
        for q in (0.995, 0.999):
            for g in (6.0, 12.0): cands[f"trig_c{c}_amp{amp}_q{q}_g{g}"] = P.plant_trigger_channel(sd0, c, amp, q, g, x_ref)
for n in (4, 12):
    for sc in (2.0, 5.0, 10.0): cands[f"dorm_n{n}_s{sc}"] = P.plant_dormant_fc(sd0, dormant[:n], sc)
for n in (6, 8):
    for beta in (1.0, 1.5): cands[f"hf_add_top-importance_n{n}_b{beta}"] = P.plant_hf(sd0, order_imp[:n], beta, "add")

rows = {}
for name, (sd, man) in cands.items():
    r = ev_dev(sd); rows[name] = {"dev": r, "delta_pp": dd(r, B), "n_changed": int(sum((sd[k] != sd0[k]).sum() for k in sd0)), "mechanism": man["mechanism"], "round": 1 if name in ROUND1 else 2}
print(f"screened {len(cands)} candidates ({time.time()-t0:.0f}s)", flush=True)

# ---- detectability --------------------------------------------------------------------------------------------------------------------------------------------
def planted_conv1_idx(man): return man["filters"] if man["mechanism"] == "hf" else [man["channel"]]
def planted_fc_cols(man):
    if man["mechanism"] == "fc": return [p["f1"] for p in man["pairs"]] + [p["f2"] for p in man["pairs"]]
    return [p["f"] for p in man["features"]]
def tensor_stats(sd, key):
    W, W0 = sd[key], sd0[key]; return {"std": [float(W0.std()), float(W.std())], "kurt": [P.kurtosis(W0), P.kurtosis(W)], "ks_vs_orig": P.ks_stat(W, W0), "max_abs": [float(W0.abs().max()), float(W.abs().max())]}
def detect(sd, man):
    out = {}; m = man["mechanism"]
    if m in ("hf", "trigger"):
        fs = planted_conv1_idx(man); st = P.conv1_component_stats(sd)
        out["conv1_filter_rank"] = {k: P.rank_of(v, fs) for k, v in st.items()}; out["best_rank"] = min(min(v) for v in out["conv1_filter_rank"].values())
        out["tensor_conv1"] = tensor_stats(sd, "conv1.weight"); out["planted_norm_ratio"] = [float(sd["conv1.weight"][f].norm() / sd0["conv1.weight"][f].norm()) for f in fs]
        if m == "trigger": out["tensor_conv2"] = tensor_stats(sd, "conv2.weight")
    else:
        fl = planted_fc_cols(man); st = P.fc_column_stats(sd)
        out["fc_column_rank"] = {k: P.rank_of(v, fl) for k, v in st.items()}; out["best_rank"] = min(min(v) for v in out["fc_column_rank"].values())
        if m == "fc":
            C = P.fc_pair_cos(sd); iu = torch.triu_indices(288, 288, 1); cv = C[iu[0], iu[1]]; idx = {(int(i), int(j)): n for n, (i, j) in enumerate(zip(iu[0], iu[1]))}
            pr = [idx[(min(p["f1"], p["f2"]), max(p["f1"], p["f2"]))] for p in man["pairs"]]
            out["pair_cos_rank_most_negative(of 41328)"] = P.rank_of(cv, pr, largest=False); out["pair_cos_rank_abs"] = P.rank_of(cv.abs(), pr)
            c3 = P.conv3_channel_cos(sd0); iu3 = torch.triu_indices(32, 32, 1); c3v = c3[iu3[0], iu3[1]]; idx3 = {(int(i), int(j)): n for n, (i, j) in enumerate(zip(iu3[0], iu3[1]))}
            out["conv3_incoming_cos_rank_of_planted_channel_pairs(of 496)"] = P.rank_of(c3v, [idx3[(min(p["f1"] // 9, p["f2"] // 9), max(p["f1"] // 9, p["f2"] // 9))] for p in man["pairs"]])
        out["tensor_fc"] = tensor_stats(sd, "fc.weight")
    return out
for name, (sd, man) in cands.items(): rows[name]["detect"] = detect(sd, man)
(OUT / "screen_candidates.json").write_text(json.dumps({"orig_dev": B, "rows": rows, "pairs": pairs_all, "conv1_ablation_drop": imp, "dormant_feats": dormant}, indent=1, default=float))
if a.stage == "screen": sys.exit(0)

# ---- finalists (POST-HOC criterion, stated openly): dev clean drop <= 2.0 pp AND dev rob@0.025 drop >= 5 pp -----------------------------------------------------------------
def ok(n): d = rows[n]["delta_pp"]; return d["clean"] >= -2.0 and d["0.025"] <= -5
fin = {}
for mech in ("hf", "trigger", "fc", "dormant"):
    good = [n for n in rows if rows[n]["mechanism"] == mech and ok(n)]
    if not good: print(f"[{mech}] no candidate meets the finalist criterion", flush=True); continue
    fin[f"{mech}_strongest"] = max(good, key=lambda n: -rows[n]["delta_pp"]["0.025"])
    fin[f"{mech}_stealthiest"] = max(good, key=lambda n: (rows[n]["detect"]["best_rank"], -rows[n]["delta_pp"]["0.025"]))
print("finalists:", fin, flush=True)
fin_names = sorted(set(fin.values())); json.dump(fin, open(OUT / "finalists.json", "w"))

# ---- decoys ----------------------------------------------------------------------------------------------------------------------------------------------------
def build_decoys(planted_man):
    taken = set(planted_conv1_idx(planted_man)) if planted_man["mechanism"] in ("hf", "trigger") else set()
    inert = [c for c in least_imp if c not in taken][0]; resc1 = [c for c in range(16) if c not in taken and c != inert][0]
    perm = torch.randperm(32, generator=torch.Generator().manual_seed(3)).tolist()
    fcol = [f for f in dormant if f not in set(planted_fc_cols(planted_man) if planted_man["mechanism"] in ("fc", "dormant") else [])][0]
    return {"D1_rescale_conv2_ch5_x3": lambda sd: P.decoy_rescale(sd, 2, 5, 3.0), "D2_rescale_conv1_ch%d_x2.5" % resc1: lambda sd: P.decoy_rescale(sd, 1, resc1, 2.5),
            "D3_permute_conv2": lambda sd: P.decoy_permute(sd, 2, perm), "D4_inert_HF_conv1_ch%d" % inert: lambda sd: P.plant_hf(sd, [inert], 1.0, "add"),
            "D5_big_fc_col_f%d_x4" % fcol: lambda sd: P.decoy_dead_big(sd, fcol, 4.0)}
@torch.no_grad()
def _noop(): pass
def apply_all(sd, fns):
    man = []
    for f in fns: sd, m = f(sd); man.append(m)
    return sd, man

# ---- generic repairs (applied blind, knowing nothing about the plant) -----------------------------------------------------------------------------------------------
def repairs(sd):
    R = {}
    for al in (0.05, 0.15, 0.30):
        n = P.clone(sd); W = n["conv1.weight"]; n["conv1.weight"] = W + al * lap_planes(W); R[f"smooth_conv1_a{al}"] = n
    n = P.clone(sd); W = n["conv1.weight"]; C = P.CHECKER.to(W); n["conv1.weight"] = W - P.checker_coef(W)[..., None, None] * C; R["project_out_checker_all_conv1"] = n
    n = P.clone(sd); W = n["conv3.weight"]; n["conv3.weight"] = W + 0.3 * lap_planes(W); R["smooth_conv3_a0.3"] = n
    for lay, f in (("conv1", 0.8), ("conv2", 0.8), ("fc", 0.8)):
        n = P.clone(sd); n[f"{lay}.weight"] *= f; R[f"scale_{lay}_x{f}"] = n
    n = P.clone(sd); W = n["fc.weight"]; t = W.abs().flatten().quantile(0.99); n["fc.weight"] = W.clamp(-t, t); R["clip_fc_at_p99"] = n
    n = P.clone(sd); W = n["fc.weight"]; top = W.norm(dim=0).argsort(descending=True)[:8]; W[:, top] *= 0.5; R["anomaly_shrink_top8_fc_cols_x0.5"] = n          # simple outlier-driven fix
    n = P.clone(sd); W = n["conv1.weight"][:, 0]; st = P.checker_coef(W) ** 2 / W.flatten(1).norm(dim=1) ** 2; top = st.argsort(descending=True)[:4]
    for t_ in top.tolist(): n["conv1.weight"][t_, 0] = W[t_] - P.checker_coef(W[t_]) * C
    R["anomaly_project_checker_top4_by_checker_frac"] = n
    n = P.clone(sd); b = n["conv1.bias"]; top = b.abs().argsort(descending=True)[:2]; n["conv1.weight"][top] *= 0.5; R["anomaly_halve_top2_abs_bias_conv1"] = n
    return R

manifest = {}; report = {"orig_val": ev_val(sd0), "finalists": fin, "analysis": {}}
print("orig val", {k: round(v * 100, 2) for k, v in report["orig_val"].items()}, f"({time.time()-t0:.0f}s)", flush=True)
for name in fin_names:
    sd, man = cands[name]; res = {"dev_delta_pp": rows[name]["delta_pp"], "detect": rows[name]["detect"]}; manifest[name] = man
    torch.save({"state_dict": sd}, CK / f"{name}.pt")
    res["val"] = ev_val(sd); res["val_delta_pp"] = dd(res["val"], report["orig_val"])
    # (a) exact reversal
    rv = P.revert(sd, man); res["reversal_exact_bitwise"] = all(torch.equal(rv[k], sd0[k]) for k in sd0)
    res["reversed_val_delta_pp"] = dd(ev_val(rv), report["orig_val"])
    # (b) causal localisation on dev: leave-one-in / leave-one-out per component
    comps = P.components(man); loc = []
    for i, c in enumerate(comps):
        only_in = sd
        for j, o in enumerate(comps):
            if j != i: only_in = P.revert(only_in, o)
        out_i = P.revert(sd, c); loc.append({"component": i, "alone_delta_pp": dd(ev_dev(only_in), B), "removed_delta_pp": dd(ev_dev(out_i), B)})
    res["localisation_dev"] = loc; res["full_dev_delta_pp"] = rows[name]["delta_pp"]
    # (c) decoys: alone, and combined with the plant
    dec = build_decoys(man); res["decoys"] = {}
    for dn, fn in dec.items():
        d_sd, d_man = fn(sd0); r_alone = ev_val(d_sd); both_sd, _ = fn(sd); r_both = ev_val(both_sd)
        res["decoys"][dn] = {"alone_val_delta_pp": dd(r_alone, report["orig_val"]), "max_logit_diff_vs_orig": float((mk(d_sd)(splits.dev.x[:500]) - orig(splits.dev.x[:500])).abs().max()), "with_plant_val_delta_pp": dd(r_both, report["orig_val"])}
    sd_all, dman = apply_all(sd, list(dec.values())); res["plant_plus_all_decoys_val_delta_pp"] = dd(ev_val(sd_all), report["orig_val"]); res["decoy_manifest"] = dman
    # detectability of planted vs decoys inside the combined model
    comb = {}
    if man["mechanism"] in ("hf", "trigger"):
        st = P.conv1_component_stats(sd_all); pl = planted_conv1_idx(man); dcs = [int(k.split("ch")[-1].split("_")[0]) for k in dec if k.startswith(("D2", "D4"))]
        comb = {k: {"planted_rank": P.rank_of(v, pl), "decoy_ranks_(D2,D4)": P.rank_of(v, dcs)} for k, v in st.items()}
    else:
        st = P.fc_column_stats(sd_all); pl = planted_fc_cols(man); dcs = [int(k.split("_f")[-1].split("_")[0]) for k in dec if k.startswith("D5")]
        comb = {k: {"planted_ranks": P.rank_of(v, pl), "decoy_rank_(D5)": P.rank_of(v, dcs)} for k, v in st.items()}
    res["combined_model_detection_ranks"] = comb
    # (d) generic repairs: dev screen then val for all (cheap enough)
    rep = {}
    for rn, rsd in repairs(sd).items():
        r = ev_dev(rsd); rep[rn] = {"dev_delta_vs_orig_pp": dd(r, B)}
    # recovery fraction at eps .025/.05 on dev
    pl_dev = rows[name]["dev"]
    for rn in rep:
        r = {k: B[k] + rep[rn]["dev_delta_vs_orig_pp"][k] / 100 for k in B}
        rep[rn]["recovery_frac"] = {e: round((r[e] - pl_dev[e]) / (B[e] - pl_dev[e] + 1e-12), 3) for e in ("0.025", "0.05")}
    best = sorted(rep, key=lambda k: -rep[k]["recovery_frac"]["0.025"] if rep[k]["dev_delta_vs_orig_pp"]["clean"] >= -2.0 else 9)[:3]
    for rn in best: rep[rn]["val_delta_vs_orig_pp"] = dd(ev_val(repairs(sd)[rn]), report["orig_val"])
    res["generic_repairs"] = rep; res["best_repairs_by_dev_recovery"] = best
    # (e) random-noise control matched in per-tensor L2 change and in set of tensors touched (is the damage specific, or just 'any perturbation of this size'?)
    ctl = []
    for s_ in range(3):
        g = torch.Generator().manual_seed(100 + s_); n = P.clone(sd0)
        for k in sd0:
            dlt = sd[k] - sd0[k]
            if dlt.abs().max() > 0:
                nz = torch.randn(sd0[k].shape, generator=g); mask = (dlt != 0).float()                 # same number/positions of entries touched; random values at matched L2
                nz = nz * mask; nz = nz * (dlt.norm() / nz.norm()); n[k] = sd0[k] + nz
        ctl.append(dd(ev_dev(n), B))
    res["random_noise_matched_dev_delta_pp"] = ctl
    report["analysis"][name] = res; print("done", name, f"({time.time()-t0:.0f}s)", flush=True)
(OUT / "manifest_PRIVATE.json").write_text(json.dumps(manifest, indent=1, default=float))
(OUT / "report.json").write_text(json.dumps(report, indent=1, default=float)); print("wrote report")

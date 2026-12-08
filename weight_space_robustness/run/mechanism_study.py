"""LOCAL-ONLY mechanism study of the seed-0 Astra edits (no API). Measures on VALIDATION data (test is never touched), diagnostics from DEV.
  python -m weight_space_robustness.run.mechanism_study --exp e0 e1 e2 ...      results -> results/mechanism/<exp>.json (resumable; --force to redo)"""
import argparse, json, time, random, numpy as np, torch
from weight_space_robustness.config import load_config, device, ROOT
from weight_space_robustness.data import load_splits
from weight_space_robustness.models import load_checkpoint
from weight_space_robustness.mechanism import *
from weight_space_robustness.interpretability import taylor_ranking

ap = argparse.ArgumentParser(); ap.add_argument("--exp", nargs="+", required=True); ap.add_argument("--n-random", type=int, default=100)
ap.add_argument("--force", action="store_true"); ap.add_argument("--out", default="results/mechanism"); a = ap.parse_args()
cfg = load_config(); dev = device(); sp = load_splits(cfg, dev); OUT = ROOT / a.out; OUT.mkdir(parents=True, exist_ok=True)
orig, _ = load_checkpoint(ROOT / "checkpoints/baseline_seed0.pt", cfg, dev); sd0 = {k: v.detach().clone() for k, v in orig.state_dict().items()}
ld = lambda n: torch.load(ROOT / f"checkpoints/edited/llm_feedback_seed0_pilot_{n}.pt", map_location=dev)["state_dict"]
saved_c1, saved_c4 = ld("c1"), ld("c4"); EPS = (0.025, 0.05, 0.10)
exact_c1 = smooth(sd0, "conv1", ASTRA_CONV1, 0.15); astra_fc = lambda sd: fc_atten(sd, ASTRA_FC, 0.8)
M_std = Measurer(orig, sp.val, cfg, "standard", EPS); _strong = []
def M_strong():
    if not _strong: _strong.append(Measurer(orig, sp.val, cfg, "strong", EPS))
    return _strong[0]
diag = shift_diagnostics(orig, sp.dev, cfg)          # what Astra's inspect_failures showed (dev data)
def save(name, obj): (OUT / f"{name}.json").write_text(json.dumps(obj, default=float, indent=1))
def fmt(r): return f"{r['name'][:34]:34s} dC {r['d_clean']:+.4f} dR.025 {r['d_robust']['0.025']:+.4f} dR.05 {r['d_robust']['0.05']:+.4f} dR.10 {r['d_robust']['0.1']:+.4f} nchg {r['n_changed']}"
def run(e):
    p = OUT / f"{e}.json"
    if p.exists() and not a.force: print("skip", e); return
    t = time.time(); globals()["do_" + e](); print(f"[{e}] done {time.time()-t:.0f}s", flush=True)

def do_e0():   # attack-noise floor on the ORIGINAL model: same weights, different attack random seeds
    res = {}
    for tier in ("standard", "strong"):
        rows = []
        for k in range(10 if tier == "standard" else 4):
            m = Measurer(orig, sp.val, cfg, tier, EPS, seed_shift=1000 * k); rows.append({str(e): float(m.base[e].mean()) for e in EPS})
        res[tier] = {"per_seed": rows, "sd": {str(e): float(np.std([r[str(e)] for r in rows], ddof=1)) for e in EPS}}
        print(tier, "attack-seed sd of robust acc:", {k: round(v, 4) for k, v in res[tier]["sd"].items()})
    res["note"] = "same weights, different PGD random starts; differences smaller than a few sd are not interpretable"; save("e0", res)

def do_e1():   # reproduce c1 / c4
    W = sd0["conv1.weight"]; per = {}
    for c in ASTRA_CONV1:
        intended = exact_c1["conv1.weight"][c] - W[c]; actual = saved_c1["conv1.weight"][c] - W[c]; err = actual - intended
        per[c] = {"intended_l2": intended.norm().item(), "actual_l2": actual.norm().item(), "error_l2": err.norm().item(), "error_rel": (err.norm() / intended.norm()).item(),
                  "max_abs_error": err.abs().max().item(), "n_elems_err_gt_0.01": int((err.abs() > 0.01).sum()), "actual_delta_sum": actual.sum().item()}
    err_only = {k: v.clone() for k, v in sd0.items()}; err_only["conv1.weight"] += saved_c1["conv1.weight"] - exact_c1["conv1.weight"]
    c4_check = (saved_c4["fc.weight"] - astra_fc(saved_c1)["fc.weight"]).abs().max().item(); c4_conv = (saved_c4["conv1.weight"] - saved_c1["conv1.weight"]).abs().max().item()
    other = max((saved_c1[k] - sd0[k]).abs().max().item() for k in sd0 if k != "conv1.weight")
    res = {"per_filter": per, "saved_c1_vs_exact_max_abs_diff": (saved_c1["conv1.weight"] - exact_c1["conv1.weight"]).abs().max().item(),
           "c4_fc_vs_fc_atten(saved_c1)_max_diff": c4_check, "c4_conv1_vs_c1_max_diff": c4_conv, "c1_other_tensors_changed_max": other,
           "exact_reproduces_saved": bool((saved_c1["conv1.weight"] - exact_c1["conv1.weight"]).abs().max() < 1e-3),
           "measured_val_standard": [M_std("exact_intended_c1", exact_c1), M_std("saved_c1", saved_c1), M_std("error_only_residual", err_only)]}
    for r in res["measured_val_standard"]: print(fmt(r))
    print("c4 fc part reproduces exactly:", c4_check < 1e-7, "| exact smoothing reproduces saved c1 within 1e-3:", res["exact_reproduces_saved"], "| max diff", res["saved_c1_vs_exact_max_abs_diff"])
    save("e1", res)

def do_e2():   # random six-filter sets, identical smoothing
    rng = random.Random(0); trials = []
    for i in range(a.n_random):
        ch = sorted(rng.sample(range(16), 6)); trials.append(M_std(f"rand_conv1_smooth_{i}", smooth(sd0, "conv1", ch, 0.15), channels=ch))
    astra = M_std("astra_six_exact", exact_c1, channels=sorted(ASTRA_CONV1))
    dc = np.array([t["d_clean"] for t in trials]); dr = np.array([t["d_robust"]["0.05"] for t in trials]); d25 = np.array([t["d_robust"]["0.025"] for t in trials])
    summ = {"n": len(trials), "d_clean_mean_sd": [dc.mean(), dc.std(ddof=1)], "d_rob05_mean_sd": [dr.mean(), dr.std(ddof=1)], "d_rob025_mean_sd": [d25.mean(), d25.std(ddof=1)],
            "astra_pct_rank_rob05": float((dr < astra["d_robust"]["0.05"]).mean()), "frac_random_ge_astra_rob05": float((dr >= astra["d_robust"]["0.05"]).mean()),
            "frac_random_ge_astra_both": float(((dr >= astra["d_robust"]["0.05"]) & (dc >= astra["d_clean"])).mean())}
    print(fmt(astra)); print({k: v for k, v in summ.items()}); save("e2", {"astra": astra, "random": trials, "summary": summ})

def conv1_rankings():
    W = sd0["conv1.weight"]; tay = {(r["layer"], r["channel"]): r["score"] for r in taylor_ranking(orig, sp.dev, cfg)}
    hf = (lap_planes(W).flatten(1).norm(dim=1) / W.flatten(1).norm(dim=1)).cpu()
    return {"rel_shift (Astra's diagnostic)": diag["conv1"]["rel"], "abs_shift": diag["conv1"]["abs"], "mean_clean_act": diag["conv1"]["clean_act"],
            "filter_l2": W.flatten(1).norm(dim=1).cpu(), "high_freq_ratio": hf, "taylor_grad (hidden from Astra)": torch.tensor([tay[("conv1", c)] for c in range(16)])}

def do_e3():
    rk = conv1_rankings(); out = {"rankings": {}, "astra_six": sorted(ASTRA_CONV1)}
    top_rel = topk(diag["conv1"]["rel"], 6); print("Astra six == top-6 by displayed rel_shift:", top_rel == ASTRA_CONV1, "(order too)" if top_rel == ASTRA_CONV1 else "", "| diag top6", top_rel)
    out["astra_equals_top6_rel_shift"] = sorted(top_rel) == sorted(ASTRA_CONV1); out["astra_order_equals_rank_order"] = top_rel == ASTRA_CONV1
    out["conv1_rel_shift_full_ranking"] = [(c, float(diag["conv1"]["rel"][c])) for c in diag["conv1"]["rel"].argsort(descending=True).tolist()]
    for name, sc in rk.items():
        top, bot = topk(sc, 6), topk(sc, 6, largest=False); J = len(set(top) & set(ASTRA_CONV1)) / len(set(top) | set(ASTRA_CONV1))
        rt, rb = M_std(f"top6[{name}]", smooth(sd0, "conv1", top, 0.15), channels=sorted(top)), M_std(f"bottom6[{name}]", smooth(sd0, "conv1", bot, 0.15), channels=sorted(bot))
        out["rankings"][name] = {"top6": rt, "bottom6": rb, "jaccard_top6_vs_astra": J}; print(fmt(rt), f"J={J:.2f}"); print(fmt(rb))
    out["smooth_all16"] = M_std("smooth_all_16", smooth(sd0, "conv1", range(16), 0.15), channels=list(range(16))); print(fmt(out["smooth_all16"])); save("e3", out)

def do_e4():
    alphas = [0.05, 0.10, 0.15, 0.20, 0.30, 0.45, 0.60, 0.80, 1.00]; rng = random.Random(1); sets = [sorted(rng.sample(range(16), 6)) for _ in range(8)]; out = {"alphas": alphas, "astra": [], "random_mean": [], "random_sd": [], "random_sets": sets}
    for al in alphas:
        out["astra"].append(M_std(f"astra_six_alpha{al}", smooth(sd0, "conv1", ASTRA_CONV1, al), alpha=al)); print(fmt(out["astra"][-1]))
        rr = [M_std(f"rand_alpha{al}", smooth(sd0, "conv1", s, al), channels=s, alpha=al) for s in sets]
        out["random_mean"].append({"d_clean": float(np.mean([r["d_clean"] for r in rr])), **{f"d_rob{e}": float(np.mean([r["d_robust"][str(e)] for r in rr])) for e in EPS}})
        out["random_sd"].append({f"d_rob{e}": float(np.std([r["d_robust"][str(e)] for r in rr], ddof=1)) for e in EPS})
    # fc strength sweep on Astra's triple
    out["fc_factors"] = [0.95, 0.9, 0.8, 0.7, 0.6, 0.5, 0.3]; out["fc_astra_triple"] = [M_std(f"fc_astra_x{f}", fc_atten(sd0, ASTRA_FC, f), factor=f) for f in out["fc_factors"]]
    for r in out["fc_astra_triple"]: print(fmt(r))
    save("e4", out)

def do_e5():
    ms = M_strong(); err = sd0["conv1.weight"].clone() + (saved_c1["conv1.weight"] - exact_c1["conv1.weight"]); err_only = {k: v.clone() for k, v in sd0.items()}; err_only["conv1.weight"] = err
    conds = {"base": sd0, "conv1_exact": exact_c1, "conv1_saved(c1)": saved_c1, "error_only": err_only, "fc_only": astra_fc(sd0), "exact+fc": astra_fc(exact_c1), "saved+fc(c4)": saved_c4}
    res, masks = {}, {}
    for n, sd in conds.items(): res[n] = ms(n, sd); masks[n] = ms.last_masks; print(fmt(res[n]))
    key = lambda n, k: masks[n][k]; ci = {}
    for k in ("clean", 0.025, 0.05, 0.10):
        for n in conds:
            if n != "base": ci[f"{n}|{k}"] = paired_ci(masks["base"][k], masks[n][k])
        ci[f"interaction_exact|{k}"] = interaction_ci(masks["base"][k], masks["conv1_exact"][k], masks["fc_only"][k], masks["exact+fc"][k])
        ci[f"interaction_saved|{k}"] = interaction_ci(masks["base"][k], masks["conv1_saved(c1)"][k], masks["fc_only"][k], masks["saved+fc(c4)"][k])
        ci[f"saved_minus_exact|{k}"] = paired_ci(masks["conv1_exact"][k], masks["conv1_saved(c1)"][k])
    for k, v in ci.items():
        if k.endswith("|0.05") or k.endswith("|clean"): print(f"  {k:34s} {v[0]:+.4f} [{v[1]:+.4f},{v[2]:+.4f}]")
    save("e5", {"tier": "strong, val", "conditions": res, "ci": ci})

def do_e6():
    rng = random.Random(2); trials = []
    for i in range(a.n_random):
        ch = sorted(rng.sample(range(32), 3)); fc = fc_atten(sd0, ch, 0.8)
        trials.append({"channels": ch, "fc_only": M_std(f"rand_fc_{i}", fc, channels=ch), "with_astra_conv1": M_std(f"rand_fc+conv1_{i}", fc_atten(exact_c1, ch, 0.8), channels=ch)})
    astra = {"fc_only": M_std("astra_fc", astra_fc(sd0)), "with_astra_conv1": M_std("astra_fc+conv1", astra_fc(exact_c1))}; summ = {}
    for k in ("fc_only", "with_astra_conv1"):
        dr = np.array([t[k]["d_robust"]["0.05"] for t in trials]); dc = np.array([t[k]["d_clean"] for t in trials]); ar = astra[k]["d_robust"]["0.05"]; ac = astra[k]["d_clean"]
        summ[k] = {"rand_d_clean_mean_sd": [dc.mean(), dc.std(ddof=1)], "rand_d_rob05_mean_sd": [dr.mean(), dr.std(ddof=1)], "astra_d_clean": ac, "astra_d_rob05": ar,
                   "frac_random_ge_astra_rob05": float((dr >= ar).mean()), "frac_random_ge_astra_both": float(((dr >= ar) & (dc >= ac)).mean()), "astra_pct_rank_rob05": float((dr < ar).mean())}
        print(k, astra[k]["name"], fmt(astra[k])); print("  ", summ[k])
    save("e6", {"astra": astra, "random": trials, "summary": summ})

def do_e7():   # deterministic heuristics from the SAME diagnostics (dev data); strong tier on val
    ms = M_strong(); rel = {l: diag[l]["rel"] for l in diag}; t = lambda l, k, big=True: topk(rel[l], k, big)
    H = {"H1 smooth top6 conv1 (a=.15)": (lambda: smooth(sd0, "conv1", t("conv1", 6), 0.15)),
         "H2 fc x0.8 top3 conv3": (lambda: fc_atten(sd0, t("conv3", 3), 0.8)),
         "H3 = H1+H2 (heuristic c4)": (lambda: fc_atten(smooth(sd0, "conv1", t("conv1", 6), 0.15), t("conv3", 3), 0.8)),
         "H4 fc x0.8 top1 conv3": (lambda: fc_atten(sd0, t("conv3", 1), 0.8)), "H5 fc x0.8 top6 conv3": (lambda: fc_atten(sd0, t("conv3", 6), 0.8)),
         "H6 fc x0.8 top9 conv3": (lambda: fc_atten(sd0, t("conv3", 9), 0.8)), "H7 fc prop-to-shift (s=.4) all conv3": (lambda: fc_prop(sd0, rel["conv3"], 0.4)),
         "H8 conv3 filters x0.8 top3": (lambda: scale_filters(sd0, "conv3", t("conv3", 3), 0.8)), "H9 smooth top6 conv2": (lambda: smooth(sd0, "conv2", t("conv2", 6), 0.15)),
         "H10 smooth top6 in conv1+conv2+conv3": (lambda: smooth(smooth(smooth(sd0, "conv1", t("conv1", 6), 0.15), "conv2", t("conv2", 6), 0.15), "conv3", t("conv3", 6), 0.15)),
         "H11 H3 + smooth top6 conv2": (lambda: smooth(fc_atten(smooth(sd0, "conv1", t("conv1", 6), 0.15), t("conv3", 3), 0.8), "conv2", t("conv2", 6), 0.15)),
         "H12 NEG: smooth bottom6 conv1 + fc x0.8 bottom3 conv3": (lambda: fc_atten(smooth(sd0, "conv1", t("conv1", 6, False), 0.15), t("conv3", 3, False), 0.8))}
    res = {}
    for n, f in H.items(): res[n] = ms(n, f()); print(fmt(res[n]))
    base_strong = ms.base; res["_reference"] = {"astra_top6_conv1": t("conv1", 6), "astra_top3_conv3": t("conv3", 3), "astra_fc": ASTRA_FC, "astra_conv1": ASTRA_CONV1}; save("e7", res)

def do_e8():   # are Astra's arithmetic slips special? random sparse errors with the SAME element count and per-element magnitudes, in the same six filters
    resid = (saved_c1["conv1.weight"] - exact_c1["conv1.weight"]); big = resid.abs() > 0.01; mags = resid[big]; n = int(big.sum())
    rng = random.Random(3); g = torch.Generator().manual_seed(3); cells = [(f, i, j) for f in ASTRA_CONV1 for i in range(3) for j in range(3)]; trials = []
    for t in range(a.n_random):
        err = torch.zeros_like(sd0["conv1.weight"]); picks = rng.sample(cells, n); perm = torch.randperm(n, generator=g)
        for (f, i, j), m in zip(picks, mags[perm]): err[f, 0, i, j] = m.abs() * (1 if rng.random() < 0.5 else -1)
        e_only = {k: v.clone() for k, v in sd0.items()}; e_only["conv1.weight"] += err
        e_ex = {k: v.clone() for k, v in exact_c1.items()}; e_ex["conv1.weight"] += err
        trials.append({"err_only": M_std(f"rand_err_only_{t}", e_only), "exact_plus_err": M_std(f"exact+rand_err_{t}", e_ex)})
    actual = {"err_only": M_std("astra_err_only", {**sd0, "conv1.weight": sd0["conv1.weight"] + resid}), "exact_plus_err": M_std("saved_c1", saved_c1)}; summ = {"n_err_elems": n, "err_l2": float(resid[big].norm())}
    for k in ("err_only", "exact_plus_err"):
        dr = np.array([x[k]["d_robust"]["0.05"] for x in trials]); dc = np.array([x[k]["d_clean"] for x in trials]); ar = actual[k]["d_robust"]["0.05"]
        summ[k] = {"rand_d_rob05_mean_sd": [dr.mean(), dr.std(ddof=1)], "rand_d_clean_mean_sd": [dc.mean(), dc.std(ddof=1)], "astra_d_rob05": ar, "astra_d_clean": actual[k]["d_clean"],
                   "frac_random_ge_astra": float((dr >= ar).mean()), "astra_pct_rank": float((dr < ar).mean())}; print(k, fmt(actual[k]), summ[k])
    save("e8", {"actual": actual, "random": trials, "summary": summ})

for e in a.exp: run(e)

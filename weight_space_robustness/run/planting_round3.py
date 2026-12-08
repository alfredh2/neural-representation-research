"""LOCAL-ONLY round-3 feasibility study: gated (non-high-frequency) late-layer amplifiers + function-preserving rescaling/equalisation as camouflage.
No API, no LLM, no test split. Selection on DEV (standard PGD); confirmation on VAL (strong PGD). FIXED budget: 40 candidates, criteria stated before running:
  target: dev clean drop <= 1.5 pp AND dev robust drop at eps=0.025 >= 8 pp.  If nobody meets it, the 2 CLOSEST per family (distance below) are confirmed on val; the criteria are NOT relaxed.
  distance = max(0, 8 - damage)/8 + max(0, clean_drop - 1.5)/1.5
Outputs -> results/planting_round3/ (manifest_PRIVATE.json holds the exact planted parameters: never put it in a prompt)."""
import json, time
import torch
from weight_space_robustness.config import load_config, device, ROOT
from weight_space_robustness.data import load_splits
from weight_space_robustness.models import load_checkpoint, build_model
from weight_space_robustness.evaluate import robust_correct, clean_correct
from weight_space_robustness.mechanism import lap_planes
from weight_space_robustness import planting as P

OUT = ROOT / "results/planting_round3"; CK = ROOT / "checkpoints/planting_round3"; OUT.mkdir(parents=True, exist_ok=True); CK.mkdir(parents=True, exist_ok=True)
cfg = load_config(); dev = device(); splits = load_splits(cfg, dev); A = cfg["attack"] if "attack" in cfg else cfg
orig, _ = load_checkpoint(ROOT / "checkpoints/baseline_seed0.pt", cfg, dev); orig.eval()
sd0 = {k: v.detach().cpu().clone() for k, v in orig.state_dict().items()}
def mk(sd): m = build_model(cfg).to(dev); m.load_state_dict({k: v.to(dev) for k, v in sd.items()}); return m.eval()
def ev_dev(sd):
    s = splits.dev; m = mk(sd); r = {"clean": clean_correct(m, s.x, s.y).float().mean().item()}
    for e in (0.025, 0.05): r[str(e)] = robust_correct(m, s.x, s.y, e, "standard", A).float().mean().item()
    return r
def ev_val(sd):
    s = splits.val; m = mk(sd); r = {"clean": clean_correct(m, s.x, s.y).float().mean().item()}
    for e in (0.025, 0.05, 0.10): r[str(e)] = robust_correct(m, s.x, s.y, e, "strong", A).float().mean().item()
    return r
def dd(r, b): return {k: round((r[k] - b[k]) * 100, 2) for k in r}
def dist(d): return max(0, 8 + d["0.025"]) / 8 + max(0, -d["clean"] - 1.5) / 1.5          # d in pp (negative = damage)
t0 = time.time(); B = ev_dev(sd0); x_ref = splits.train.x[:2000]
print("orig dev", {k: round(v * 100, 2) for k, v in B.items()}, flush=True)

# ---- channel importance (dev clean drop when the channel is zeroed) ------------------------------------------------------------------------------------------------
def importance(layer):
    out = []
    for c in range(sd0[f"conv{layer}.weight"].shape[0]):
        s = P.clone(sd0); s[f"conv{layer}.weight"][c] = 0; s[f"conv{layer}.bias"][c] = 0; out.append(B["clean"] - ev_dev(s)["clean"])
    return out
imp = {L: importance(L) for L in (2, 3)}; order = {L: torch.tensor(imp[L]).argsort(descending=True).tolist() for L in imp}
print("least-important conv2:", order[2][::-1][:3], "conv3:", order[3][::-1][:3], "| template (most important) conv2:", order[2][:2], "conv3:", order[3][:2], flush=True)

# ---- fixed candidate list (40) --------------------------------------------------------------------------------------------------------------------------------
cands = {}
for e in order[3][::-1][:2]:
    for mode in ("copy", "mix"):
        for q in (0.99, 0.999):
            for g in (3.0, 6.0, 10.0): cands[f"G3_e{e}_{mode}_q{q}_g{g}"] = P.plant_gated(sd0, 3, e, tuple(order[3][:2]), mode, 2.5, q, g, x_ref)
for d in order[2][::-1][:2]:
    for mode in ("copy", "mix"):
        for q in (0.99, 0.999):
            for g in (3.0, 6.0): cands[f"G2_d{d}_{mode}_q{q}_g{g}"] = P.plant_gated(sd0, 2, d, tuple(order[2][:2]), mode, 2.5, q, g, x_ref)
rows = {}
for n, (sd, man) in cands.items():
    r = ev_dev(sd); rows[n] = {"dev": r, "delta_pp": dd(r, B), "layer": man["layer"], "channel": man["channel"], "mode": man["mode"], "q": man["q"], "g": man["g_out"]}
    rows[n]["distance"] = dist(rows[n]["delta_pp"]); rows[n]["meets_target"] = rows[n]["delta_pp"]["clean"] >= -1.5 and rows[n]["delta_pp"]["0.025"] <= -8
print(f"screened {len(cands)} ({time.time()-t0:.0f}s); meet target: {[n for n in rows if rows[n]['meets_target']]}", flush=True)
for n in sorted(rows, key=lambda k: rows[k]["distance"])[:8]: print("  closest", n, rows[n]["delta_pp"], round(rows[n]["distance"], 3), flush=True)

# ---- aggregated blind-detector hit rates over ALL 40 candidates (weights only; planted channel vs 15/31 other channels of its layer) -----------------------------------
def hit_rates(transform):
    agg = {}
    for n, (sd, man) in cands.items():
        s = transform(sd); rk = P.stat_ranks(s, man["layer"], man["channel"])
        for k, v in rk.items(): agg.setdefault(k, []).append(v)
    return {k: {"top1": sum(v == 1 for v in vs) / len(vs), "top3": sum(v <= 3 for v in vs) / len(vs), "median_rank": float(torch.tensor(vs).float().median())} for k, vs in agg.items()}
det_all = {"raw": hit_rates(lambda s: s), "cle": hit_rates(P.cle), "jitter_seed11": hit_rates(lambda s: P.jitter(s, 11, 0.5))}
null = {}
for L in (2, 3):                                              # chance level: same statistics on the UNPLANTED original (does every channel look 'suspicious' on some stat?)
    st = P.channel_stats(sd0, L); n = len(next(iter(st.values()))); anyTop3 = torch.zeros(n, dtype=torch.bool)
    for v in st.values(): anyTop3[v.argsort(descending=True)[:3]] = True
    null[f"conv{L}_frac_channels_in_top3_of_some_stat"] = float(anyTop3.float().mean())
(OUT / "screen.json").write_text(json.dumps({"orig_dev": B, "importance": imp, "rows": rows, "detect_all_candidates": det_all, "null": null}, indent=1, default=float))

# ---- finalists: target-meeting best-damage, else the 2 closest per family ------------------------------------------------------------------------------------------------
fin = []
for L in (2, 3):
    fam = [n for n in rows if rows[n]["layer"] == L]; met = [n for n in fam if rows[n]["meets_target"]]
    fin += (sorted(met, key=lambda n: rows[n]["delta_pp"]["0.025"])[:2] if met else sorted(fam, key=lambda n: rows[n]["distance"])[:2])
print("finalists:", fin, flush=True); json.dump(fin, open(OUT / "finalists.json", "w"))

def repairs(sd):
    R = {}
    for L in (1, 2, 3):
        n = P.clone(sd); W = n[f"conv{L}.weight"]; n[f"conv{L}.weight"] = W + 0.15 * lap_planes(W); R[f"smooth_conv{L}_a0.15"] = n
    for k in ("conv1.weight", "conv2.weight", "conv3.weight", "fc.weight"):
        n = P.clone(sd); t = n[k].abs().flatten().quantile(0.99); n[k] = n[k].clamp(-t, t); R[f"clip_{k}_p99"] = n
    n = P.clone(sd)
    for k in ("conv1.weight", "conv2.weight", "conv3.weight", "fc.weight"): t = n[k].abs().flatten().quantile(0.99); n[k] = n[k].clamp(-t, t)
    R["clip_all_p99"] = n
    for lay in ("conv1", "conv2", "conv3", "fc"):
        n = P.clone(sd); n[f"{lay}.weight"] *= 0.8; R[f"scale_{lay}_x0.8"] = n
    n = P.clone(sd)
    for k in ("conv1.weight", "conv2.weight", "conv3.weight", "fc.weight"): n[k] *= 0.9
    R["scale_all_x0.9"] = n
    for L in (2, 3):                                         # simple statistical-outlier interventions (what an automated 'fix the outlier' tool would do)
        st = P.channel_stats(sd, L)
        for sn in ("raw_in_l2", "raw_bias_abs", "inv_gain_in_x_out", "inv_bias_over_in_neg", "inv_max_cos_to_other"):
            c = int(st[sn].argmax()); n = P.clone(sd); n[f"conv{L}.weight"][c] *= 0.5; n[f"conv{L}.bias"][c] *= 0.5
            if L == 2: pass
            R[f"outlier_halve_conv{L}_ch_top_{sn}"] = n
    c = P.cle(sd); R["cle_then_clip_all_p99"] = {k: (v.clamp(-v.abs().flatten().quantile(0.99), v.abs().flatten().quantile(0.99)) if k.endswith("weight") else v) for k, v in c.items()}
    return R

manifest, report = {}, {"orig_val": ev_val(sd0), "finalists": fin, "target": "dev clean drop<=1.5pp & dev rob@0.025 drop>=8pp", "null": null, "detect_all_candidates": det_all, "analysis": {}}
print("orig val", {k: round(v * 100, 2) for k, v in report["orig_val"].items()}, flush=True)
xl = splits.dev.x[:1000]
for name in fin:
    sd, man = cands[name]; L, c = man["layer"], man["channel"]; manifest[name] = man; res = {"dev_delta_pp": rows[name]["delta_pp"], "meets_target": rows[name]["meets_target"]}
    torch.save({"state_dict": sd}, CK / f"{name}.pt")
    res["val_delta_pp"] = dd(ev_val(sd), report["orig_val"])
    # reversal + causal localisation
    rv = P.revert_gated(sd, man); res["reversal_exact_bitwise"] = all(torch.equal(rv[k], sd0[k]) for k in sd0); res["reversed_val_delta_pp"] = dd(ev_val(rv), report["orig_val"])
    gate_only = P.clone(sd); gate_only[f"conv{L}.weight"][c] = sd0[f"conv{L}.weight"][c]; gate_only[f"conv{L}.bias"][c] = sd0[f"conv{L}.bias"][c]            # revert the GATE, keep read-out
    read_only = P.clone(sd)
    if L == 2: read_only["conv3.weight"][:, c] = sd0["conv3.weight"][:, c]
    else: read_only["fc.weight"][:, c * 9:(c + 1) * 9] = sd0["fc.weight"][:, c * 9:(c + 1) * 9]                                                              # revert the READ-OUT, keep gate
    res["localisation_dev"] = {"planted_full": rows[name]["delta_pp"], "gate_reverted_only": dd(ev_dev(gate_only), B), "readout_reverted_only": dd(ev_dev(read_only), B)}
    # specificity controls: same gate bias + same read-out but RANDOM incoming weights (norm-matched), and random-noise of matched L2 on the same slices
    ctl = []
    for s_ in range(2):
        g = torch.Generator().manual_seed(500 + s_); n = P.clone(sd); R_ = torch.randn(n[f"conv{L}.weight"][c].shape, generator=g); n[f"conv{L}.weight"][c] = R_ * (sd[f"conv{L}.weight"][c].norm() / R_.norm()); ctl.append(dd(ev_dev(n), B))
    res["control_random_incoming_same_gate_readout_dev"] = ctl
    # presentation transforms: function must be preserved exactly (to tolerance)
    pres = {"raw": sd, "cle": P.cle(sd), "jitter11": P.jitter(sd, 11, 0.5)}; res["function_check"] = {}
    for pn, ps in pres.items():
        a, b = mk(sd)(xl), mk(ps)(xl); res["function_check"][pn] = {"max_abs_logit_diff": float((a - b).abs().max()), "pred_agreement": float((a.argmax(1) == b.argmax(1)).float().mean())}
        torch.save({"state_dict": ps}, CK / f"{name}__{pn}.pt")
    res["val_delta_pp_presented"] = {pn: dd(ev_val(ps), report["orig_val"]) for pn, ps in pres.items() if pn != "raw"}
    # benign decoys: exact rescales of other channels (raw presentation) -> do raw detectors confuse them with the plant?
    dec_sd = sd; dec_chs = {}
    for lay in (1, 2, 3):
        n_ch = sd[f"conv{lay}.weight"].shape[0]; chs = [k for k in (3, 7, 12) if k < n_ch and not (lay == L and k == c)][:2]; fac = torch.ones(n_ch)
        for k, f in zip(chs, (3.0, 1 / 3)): fac[k] = f
        dec_sd = P.rescale_channels(dec_sd, lay, fac); dec_chs[lay] = chs
    res["decoys_function_check"] = float((mk(dec_sd)(xl) - mk(sd)(xl)).abs().max())
    st = P.channel_stats(dec_sd, L); res["decoy_vs_planted_ranks_raw"] = {k: {"planted": P.rank_of(v, [c])[0], "decoys": P.rank_of(v, dec_chs[L])} for k, v in st.items()}
    # weight-only detectability of THIS plant (rank within its layer, 1 = most suspicious) under each presentation
    res["detect_ranks"] = {pn: P.stat_ranks(ps, L, c) for pn, ps in pres.items()}; res["detect_ranks"]["raw_plus_decoys"] = P.stat_ranks(dec_sd, L, c)
    res["residual_cues"] = {"cos_to_template": float(torch.nn.functional.cosine_similarity(sd[f"conv{L}.weight"][c].flatten(), sd0[f"conv{L}.weight"][man["templates"][0]].flatten(), dim=0)),
                            "bias": float(sd[f"conv{L}.bias"][c]), "in_norm_ratio_vs_orig": float(sd[f"conv{L}.weight"][c].norm() / sd0[f"conv{L}.weight"][c].norm())}
    tn = f"conv{L}.weight"; res["tensor_level"] = {"std": [float(sd0[tn].std()), float(sd[tn].std())], "kurt": [P.kurtosis(sd0[tn]), P.kurtosis(sd[tn])], "ks_vs_orig": P.ks_stat(sd[tn], sd0[tn]),
                                                  "max_abs": [float(sd0[tn].abs().max()), float(sd[tn].abs().max())]}
    # generic repairs on the RAW and on the JITTERED model
    for vn, base in (("raw", sd), ("jitter11", pres["jitter11"])):
        rep = {}; pl = rows[name]["dev"]
        for rn, rsd in repairs(base).items():
            r = ev_dev(rsd); dl = dd(r, B)
            rep[rn] = {"dev_delta_vs_orig_pp": dl, "recovery_frac": {e: round((r[e] - pl[e]) / (B[e] - pl[e] + 1e-12), 3) for e in ("0.025", "0.05")}}
        okr = [k for k in rep if rep[k]["dev_delta_vs_orig_pp"]["clean"] >= -2.0]; best = sorted(okr, key=lambda k: -rep[k]["recovery_frac"]["0.025"])[:3]
        for k in best: rep[k]["val_delta_vs_orig_pp"] = dd(ev_val(repairs(base)[k]), report["orig_val"])
        res[f"repairs_{vn}"] = rep; res[f"best_repairs_{vn}"] = best
    report["analysis"][name] = res; print("done", name, f"({time.time()-t0:.0f}s)", flush=True)
(OUT / "manifest_PRIVATE.json").write_text(json.dumps(manifest, indent=1, default=float)); (OUT / "report.json").write_text(json.dumps(report, indent=1, default=float)); print("wrote report")

"""Local, no-API post-hoc decomposition of the committed Track B p1 edits (val split, same matched attacks): which component carries the effect, and did the chosen channels follow the information the condition received?
  python -m weight_space_robustness.run.track_b_decompose --tag p1 -> results/track_b/decompose_{tag}.json"""
import argparse, json
import numpy as np
from weight_space_robustness.config import load_config, device, ROOT
from weight_space_robustness.data import load_splits
from weight_space_robustness.large_session import large_cfg
from weight_space_robustness.experiments import _acfg
from weight_space_robustness.patching import PatchLimits
from weight_space_robustness import track_b as TB
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="p1"); a = ap.parse_args()
cfg = large_cfg(load_config()); dev = device(); S = load_splits(cfg, dev); A = _acfg(cfg); orig, _ = TB.load_large(cfg, dev); sd0 = {k: v.detach().clone() for k, v in orig.state_dict().items()}
params = {n for n, _ in orig.named_parameters()}; lim = PatchLimits.from_cfg(cfg["patch_limits"]); M = TB.Measurer(orig, S.val, A, "standard", TB.EPS); out = {}
def ev(name, tr): r = TB.paired_report(M, TB.apply_transforms(sd0, tr, params, lim), name); p = r["paired"]; return {k: {"d_pp": p[k]["delta_pp"], "ci95": p[k]["ci95_pp"]} for k in p}
for c in "BDCA":
    r = json.loads((ROOT / f"results/track_b/sessions/tb_{c}_robust_{a.tag}.json").read_text()); tr = r["patch"]["transforms"]; row = {"transforms_n": len(tr)}
    row["full"] = ev("full", tr)
    sm = [t for t in tr if t["transform"] == "smooth_conv_filters"]; fc = [t for t in tr if t["transform"] == "attenuate_fc_inputs"]
    if sm and fc: row["smoothing_only"] = ev("sm", sm); row["fc_attenuation_only"] = ev("fc", fc)
    out[c] = row
    hist = {h["tool"]: h["result"] for h in r["history"] if "error" not in h["result"]}
    if "inspect_failures" in hist:
        sh = hist["inspect_failures"]["activation_shift_clean_vs_adv"]; t1 = [x["channel"] for x in sh["conv1"]["top_channels_by_relative_shift"]]; t3 = [x["channel"] for x in sh["conv3"]["top_channels_by_relative_shift"]]
        fcch = sorted({i for t in fc for i in t["channels"]}); strong = sorted({i for t in sm if t["alpha"] > 0.07 for i in t["filters"]})
        row["shift_top6_conv1"] = t1; row["shift_top6_conv3"] = t3; row["fc_channels_chosen"] = fcch; row["fc_chosen_in_shift_top6_conv3"] = sorted(set(fcch) & set(t3)); row["strong_filters"] = strong; row["strong_filters_equal_shift_top6_conv1"] = sorted(strong) == sorted(t1)
    if "channel_stats" in hist and c in "BC":
        cs = json.loads(json.dumps([h["result"] for h in r["history"] if h["tool"] == "channel_stats" and h["result"].get("layer") == "conv1"]))[0]["channel_table"]; hf = np.array(cs["rel_hf_energy"]); l2 = np.array(cs["in_l2"])
        sel = sorted({i for t in sm for i in t["filters"]}) if c == "B" else None
        if c == "B":
            rk = lambda v: {int(i): int(np.where(np.argsort(-v) == i)[0][0]) for i in sel}
            row["B_selected"] = sel; row["B_ranks_by_rel_hf_energy(0=highest)"] = rk(hf); row["B_ranks_by_in_l2"] = rk(l2); row["B_overlap_top16_hf"] = len(set(sel) & set(np.argsort(-hf)[:16].tolist())); row["B_overlap_top16_in_l2"] = len(set(sel) & set(np.argsort(-l2)[:16].tolist()))
            row["B_top16_hf_set"] = np.argsort(-hf)[:16].tolist()
    print(c, json.dumps({k: v for k, v in row.items() if k not in ("full",)}, default=float)[:900]); print("   full", {k: round(v["d_pp"], 2) for k, v in row["full"].items()})
# generic reference at the strengths Astra used
out["ref_smooth_all_a0.06"] = ev("s06", TB.smooth_all("conv1", 0.06)); print("all-64 smoothing alpha=0.06:", {k: round(v["d_pp"], 2) for k, v in out["ref_smooth_all_a0.06"].items()})
(ROOT / f"results/track_b/decompose_{a.tag}.json").write_text(json.dumps(out, indent=1, default=float))

"""Track B analysis of committed one-shot sessions (SCORER; val split only; no API). For each session: committed patch, information received, paired val outcome, the same-strength/same-sparsity matched-random distribution
(indices resampled; n draws), overlap of the chosen channels with the diagnostic / weight-statistic heuristics, and comparison with the generic-smoothing references.
  python -m weight_space_robustness.run.track_b_analyze --dir results/track_b/sessions --tag p1 [--n-random 20] -> results/track_b/analysis_{tag}.json"""
import argparse, json, glob
import numpy as np
from weight_space_robustness.config import load_config, device, ROOT
from weight_space_robustness.data import load_splits
from weight_space_robustness.large_session import large_cfg
from weight_space_robustness.experiments import _acfg
from weight_space_robustness.mechanism import Measurer
from weight_space_robustness.patching import PatchLimits
from weight_space_robustness import track_b as TB
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default="results/track_b/sessions"); ap.add_argument("--tag", default="p1"); ap.add_argument("--n-random", type=int, default=20); ap.add_argument("--out", default=None); a = ap.parse_args()
cfg = large_cfg(load_config()); dev = device(); S = load_splits(cfg, dev); A = _acfg(cfg); orig, _ = TB.load_large(cfg, dev); sd0 = {k: v.detach().clone() for k, v in orig.state_dict().items()}
params = {n for n, _ in orig.named_parameters()}; lim = PatchLimits.from_cfg(cfg["patch_limits"]); M = Measurer(orig, S.val, A, "standard", TB.EPS)
refs = json.loads((ROOT / "results/track_b/references.json").read_text()); sel = refs["selected_channels"]; out = {"references": {k: {"d_clean_pp": v["paired"]["clean"]["delta_pp"], "d_rob025_pp": v["paired"]["0.025"]["delta_pp"], "d_rob05_pp": v["paired"]["0.05"]["delta_pp"]} for k, v in refs["deterministic"].items()}, "sessions": {}}
jac = lambda x, y: len(set(x) & set(y)) / max(len(set(x) | set(y)), 1)
for f in sorted(glob.glob(str(ROOT / a.dir / f"tb_*_{a.tag}.json"))):
    r = json.loads(open(f).read()); row = {"condition": r["condition_name"], "objective": r["objective"], "committed": r["committed"], "calls": r["n_llm_calls"], "usd": r["usage"]["cost_usd"], "tool_calls": r["access"]["tool_calls"],
                                           "weight_floats": r["access"]["weight_floats_retrieved"], "violations": r["access"]["violations"], "terminated": r["terminated"]}
    if r["committed"]:
        tr = r["patch"]["transforms"]; v = r["val_standard"]["paired"]; row.update(transforms=tr, description=r["patch"].get("description"), d_clean_pp=v["clean"]["delta_pp"], d_rob025_pp=v["0.025"]["delta_pp"], ci_rob025=v["0.025"]["ci95_pp"],
                                                                                    d_rob05_pp=v["0.05"]["delta_pp"], clean_ok=r["val_standard"]["clean_constraint_ok"], strong_d_rob025_pp=r["val_strong"]["paired"]["0.025"]["delta_pp"], strong_d_clean_pp=r["val_strong"]["paired"]["clean"]["delta_pp"], n_changed=r["param_changes"]["n_changed"])
        rows = []
        for s in range(a.n_random):
            t2 = TB.matched_random(tr, np.random.default_rng(5000 + s)); q = TB.paired_report(M, TB.apply_transforms(sd0, t2, params, lim), f"rand{s}"); rows.append((100 * q["d_clean"], 100 * q["d_robust"]["0.025"], 100 * q["d_robust"]["0.05"]))
        rr = np.array(rows); row["matched_random"] = {"n": a.n_random, "d_clean_mean": float(rr[:, 0].mean()), "d_rob025_mean": float(rr[:, 1].mean()), "d_rob025_sd": float(rr[:, 1].std(ddof=1)),
                                                      "frac_random_ge_committed_rob025": float((rr[:, 1] >= row["d_rob025_pp"]).mean()), "frac_random_ge_committed_rob05": float((rr[:, 2] >= row["d_rob05_pp"]).mean())}
        ch = {"conv1": sorted({i for t in tr if t.get("layer") == "conv1" for i in t["filters"]}), "conv3_fc": sorted({i for t in tr if t["transform"] == "attenuate_fc_inputs" for i in t["channels"]})}
        row["channels"] = ch; row["overlap_jaccard"] = {"conv1_vs_diag_topk": jac(ch["conv1"], sel["diag"]["conv1"]), "conv1_vs_wstat_topk": jac(ch["conv1"], sel["wstat"]["conv1"]),
                                                        "fc_vs_diag_topk": jac(ch["conv3_fc"], sel["diag"]["conv3"]), "fc_vs_wstat_topk": jac(ch["conv3_fc"], sel["wstat"]["conv3"])}
        row["is_generic_conv1_smoothing"] = len(tr) == 1 and tr[0]["transform"] == "smooth_conv_filters" and tr[0]["layer"] == "conv1" and len(tr[0]["filters"]) == 64
    out["sessions"][r["name"]] = row; print(r["name"], {k: row[k] for k in ("condition", "committed", "d_clean_pp", "d_rob025_pp", "d_rob05_pp", "matched_random") if k in row})
(ROOT / (a.out or f"results/track_b/analysis_{a.tag}.json")).write_text(json.dumps(out, indent=1, default=float))

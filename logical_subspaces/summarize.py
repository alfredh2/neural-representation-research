"""Build results/logical_subspaces.json from the raw outputs in runs/logical_subspaces/results/ (no model is loaded).
  python -m logical_subspaces.summarize"""
import json
import math
from collections import Counter

import numpy as np
import pandas as pd

from logical_subspaces.config import PKG, ROOT

R = ROOT / "results"
OUT = PKG.parent / "results" / "logical_subspaces.json"
J = lambda p: json.load(open(R / p))
SPLITS, CONDS = ["items", "families", "nonwords"], ["intact", "retain", "ablate"]


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


# ---- rank-2 layer-22 MVS: intact / retained / ablated, three seeds
M = {s: J(f"mvs_rank2_seed{s}/eval_metrics.json") for s in range(3)}
TS = [J(f"mvs_rank2_seed{s}/train_summary.json") for s in range(3)]
phase0 = {}
for sp in SPLITS:
    for c in CONDS:
        v = [M[s]["conditions"][c]["logic"][sp]["overall"]["acc"] for s in range(3)]
        phase0[f"{c}/{sp}"] = {"seed_values": v, "mean": float(np.mean(v)), "n_per_seed": 256, "seed0_wilson95": list(wilson(round(v[0] * 256), 256))}
ci_from_eval = {f"{c}/{sp}": {k: M[0]["conditions"][c]["logic"][sp]["overall"][k] for k in ("n", "acc", "ci95", "invalid_rate")} for c in CONDS for sp in SPLITS}
ablate_diag = {}
for s in range(3):
    p = pd.read_json(R / f"mvs_rank2_seed{s}/eval_predictions.jsonl", lines=True)
    d = p[(p.condition == "ablate") & (p.task == "logic/items")]
    p1 = np.clip(d.p_1.values / np.clip(d.p_1.values + d.p_2.values, 1e-12, None), 1e-12, 1 - 1e-12)
    freq = Counter(d.first_char)
    ablate_diag[str(s)] = {"acc": float(d.correct.mean()), "predicted_char_counts": dict(freq), "constant_prediction": len(freq) == 1, "mean_p1": float(p1.mean())}

# ---- answer-format, logit-margin and non-logic controls
ST = J("phase05/exp1_exp4_stats.json")
st = ST["stats"]
fmt_tab = {}
for f in ["num_orig", "num_rev", "ab_orig", "ab_rev", "yn"]:
    row = {"intact": {"acc": st[f"logic/{f}/intact"]["acc"], "auc": st[f"logic/{f}/intact"]["auc"]}}
    for c in ("retain", "ablate"):
        row[c] = {k: [st[f"logic/{f}/{c}_s{s}"][src] for s in range(3)]
                  for k, src in (("acc", "acc"), ("auc", "auc"), ("best_threshold_acc", "best_threshold_acc"), ("pred_first_label_frac", "pred_aff"))}
    row["n"] = st[f"logic/{f}/intact"]["n"]
    fmt_tab[f] = row
ctrl_tab = {}
for name in ("language_localizer", "prontoqa", "mmlu_binary"):
    row = {"n": st[f"control/{name}/intact"]["n"], "intact": {"acc": st[f"control/{name}/intact"]["acc"], "auc": st[f"control/{name}/intact"]["auc"]}}
    for c in ("retain", "ablate"):
        row[c] = {k: [st[f"control/{name}/{c}_s{s}"][src] for s in range(3)] for k, src in (("acc", "acc"), ("auc", "auc"), ("pred_first_label_frac", "pred_aff"))}
    ctrl_tab[name] = row

# ---- counterfactual coordinate patching (matched premise-swapped pairs, num_orig format)
res = J("phase05/exp3_patching.json")["groups"]["match_num_orig"]["results"]
names = sorted({k.split("|")[0] for k in res})
transplant = {f"{n}/{pos}": round(res[f"{n}|{pos}"]["transfer"], 3) for n in names if not n.startswith("rand_") for pos in ("all", "last")}
for kind in ("rand_gauss", "rand_topvar"):
    transplant[f"{kind}/all"] = round(max(abs(res[f"{n}|all"]["transfer"]) for n in names if n.startswith(kind)), 4)

# ---- native-unit concentration of the consensus verdict write (layers 19-22)
S23 = J("phase1/stage2_3.json")
cl = S23["analyses"]["cons/logic"]
FR = ["top0.1%", "top1%", "top5%", "top10%"]
nat = {k: cl["native"]["pooled"][k][0] for k in FR + ["n_eff", "gini"]}
hp = cl["nulls"]["true_haar"]["pooled"]
haar = {k: {"mean": float(np.mean(hp[k])), "min": float(np.min(hp[k])), "max": float(np.max(hp[k])), "n_draws": len(hp[k])} for k in FR + ["n_eff"]}
sh = cl["nulls"]["shuffled_alignment"]["pooled"]
shuf = {k: {"mean": float(np.mean(sh[k])), "max": float(np.max(sh[k]))} for k in FR}
margs = {m: {k: cl["native"][m][k][0] for k in FR} for m in ("marginal_g", "marginal_delta")}
other = {a: {"native_top1": S23["analyses"][a]["native"]["pooled"]["top1%"][0],
             "haar_top1_mean": float(np.mean(S23["analyses"][a]["nulls"]["true_haar"]["pooled"]["top1%"]))}
         for a in ("cons/localizer", "cons/prontoqa", "s0/logic", "s1/logic")}

# signed reconstruction of the held-out class difference by the training-selected top-k units
s3 = {}
q = S23["stage3"]["logic"]
for k, n in q["native"].items():
    rd, th = q["random"][k], q["true_haar_top"].get(k)
    s3[k] = dict(native_frac=round(n["frac"], 3), native_r2=round(n["r2"], 3), rand_mean=round(rd["frac_mean"], 3), rand_max=round(rd["frac_max"], 3),
                 **({"haar_mean": round(th["frac_mean"], 3), "haar_max": round(th["frac_max"], 3), "haar_r2": round(th["r2_mean"], 3)} if th else {}))

# causal E_gap: fraction of the answer-margin class-gap loss of d_c ablation reproduced by ablating a unit set
z = np.load(R / "phase1/stage4/conditions.npz", allow_pickle=True)
meta = np.load(R / "phase1/stage4/eval_meta.npz")
GR, AC = meta["groups"], meta["accept"]
conds = sorted({k.split("||")[0] for k in z.files if k.endswith("||margin")})
TASKS = {"num_orig": "logic_num_orig", "num_rev": "logic_num_rev", "localizer": "localizer", "prontoqa": "prontoqa"}


def gap(n, g):
    m, a = z[f"{n}||margin"][GR == g], AC[GR == g]
    return m[a].mean() - m[~a].mean()


def egap(n, g):
    return float((gap("intact", g) - gap(n, g)) / (gap("intact", g) - gap("dc_ablation", g)))


K = [4, 16, 64, 256, 512, 2458]
e_native = {k: {t: round(egap(f"native|consensus|k={k}|mean|all", g), 3) for t, g in TASKS.items()} for k in K}
e_act = {k: {t: round(egap(f"actonly|consensus|k={k}|mean|all", g), 3) for t, g in TASKS.items()} for k in K}
e_ctrl = {}
for fam in ("random", "actmatched", "alignmatched", "rotated_top", "rotated_random"):
    for k in K:
        cs = [n for n in conds if n.startswith(f"{fam}|consensus|k={k}|")]
        if cs:
            e = [egap(c, "logic_num_orig") for c in cs]
            e_ctrl.setdefault(fam, {})[str(k)] = dict(n=len(cs), mean=round(float(np.mean(e)), 3), lo=round(min(e), 3), hi=round(max(e), 3))

# ---- held-out generic floor of the top-1% share (preregistered null families)
fam = J("phase7/stage0_falsification.json")["summary"]
stage0 = {k: {"share_heldout_mean": fam[k]["share_heldout"]["mean"], "share_heldout_max": fam[k]["share_heldout"]["max"],
              "neff_heldout_mean": fam[k]["neff_heldout"]["mean"], "n_draws": fam[k]["share_heldout"]["n"]}
          for k in ("a_native_dc_true", "b_shuffled_labels_dc", "e_irrelevant_partitions_dc", "f_residual_PCs_true", "c_random_directions_true",
                    "g_unembedding_pairs_true", "h_haar_rotations_dc")}

# ---- rank x layer sweep (logic task, 300 steps, seed 0, validation contents)
sweep = []
for h in (19, 21, 23, 25):
    for r in (1, 2, 4):
        v = J(f"phase7/stage1/sweep/L_h{h}_r{r}.json")["val"]
        sweep.append(dict(task="L", hook=h, rank=r, val_kl=round(v["kl_retain"], 3), intact=round(v["acc_intact"], 2), retain=round(v["acc_retain"], 2), ablate=round(v["acc_ablate"], 2)))
layer_sweep = {str(i): {k: J(f"sweep_idx{i}_300steps/train_summary.json")[k] for k in ("final_kl_median_last5", "steps")} for i in (21, 22, 23, 24)}

out = {
    "_about": "Qwen3-8B logical-subspace / native-neuron study. Every number is read from saved outputs under runs/logical_subspaces/results.",
    "model": {"name": "Qwen3-8B (bf16, frozen)", "hidden_size": 4096, "layers": 36, "mlp_width": 12288, "revision": ST["model_revision"]},
    "mvs_rank2_layer22": {
        "hook": "residual_index=23 = HF hidden_states[23] = output of 0-based decoder layer 22", "rank": 2, "steps": 1600, "n_per_split_per_seed": 256, "seeds": [0, 1, 2],
        "accuracy": phase0, "seed0_eval_json_ci95": ci_from_eval, "final_kl_median_last5": [t["final_kl_median_last5"] for t in TS],
        "ablated_prediction_diagnostics_items": ablate_diag},
    "layer_convention_sweep_rank2_300steps": layer_sweep,
    "format_logit_controls_768_items_3_seeds": fmt_tab,
    "language_identification_and_other_controls_n128": ctrl_tab,
    "transplantation_num_orig_896_trials_transfer": transplant,
    "native_concentration_consensus_logic": {
        "definition": "pooled layers 19-22 (q=4x12288=49152 units); Delta_j = delta_j*g_j; share of sum|Delta_j| in top fraction; training prompts",
        "native": nat, "true_haar_n20": haar, "shuffled_alignment": shuf, "marginals": margs, "other_analyses": other},
    "stage0_generic_floor_heldout_top1pct": stage0,
    "signed_reconstruction_logic_heldout": s3,
    "causal_E_gap_logic": {"native_topk": e_native, "activation_only_topk": e_act, "controls": e_ctrl},
    "rank_layer_stage1_task_L_300steps_seed0_val": sweep,
    "sources": {"mvs": "results/mvs_rank2_seed{0,1,2}/", "formats_and_transplant": "results/phase05/", "neurons": "results/phase1/",
                "generic_floor_and_sweep": "results/phase7/", "layer_convention": "results/sweep_idx{21..24}_300steps/"},
}
json.dump(out, open(OUT, "w"), indent=1, default=float)
print("wrote", OUT)

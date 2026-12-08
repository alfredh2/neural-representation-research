"""Build results/weight_space_robustness.json from the raw outputs in runs/weight_space_robustness/ (no training, attacks or API calls).
Every entry carries `source`, a path relative to the runs directory."""
import json, glob, pathlib, statistics as st
from weight_space_robustness.config import ROOT, PKG
OUT = PKG.parent / "results" / "weight_space_robustness.json"
import os; os.chdir(ROOT)
J = lambda p: json.load(open(ROOT / p))
pp = lambda x: None if x is None else round(100 * x, 4)
def rnd(x, n=4): return None if x is None else round(x, n)

out = {}
out["meta"] = {
 "purpose": "Audit of experiments on whether gpt-6-astra can read CNN weights and propose edits that improve L-inf adversarial robustness (Fashion-MNIST).",
 "generated_from": "existing result files only; see each entry's `source`",
 "no_new_compute": True,
 "split_policy": ("dev (3,000) = only labelled data LLM tooling could reach; val (5,000) = harness-only candidate selection AND (for most later experiments) the reported split; "
                  "test (official 10,000) = used ONLY by the original `finalize` step of the first (small-CNN, seed 0) phase to report controls/pilots once per method. "
                  "No later experiment (Track A, Track B, follow-ups, replication, planting, in-context editing, mechanism study) loaded the test split. "
                  "This report script loads no data at all; test-split numbers below are copied from files written at that time and are labelled split=test."),
 "winners_curse_note": "Wherever the harness selected a candidate on val and the same val is reported (Stage-1 A/B/C, H, feedback pilot c4), the val numbers are optimistically biased.",
 "units": "accuracy in percent; deltas in percentage points (pp) vs the matched unedited checkpoint",
}
att = __import__("yaml").safe_load(open(PKG / "configs/attack.yaml")); dat = __import__("yaml").safe_load(open(PKG / "configs/fashion_mnist.yaml"))
out["protocol"] = {
 "source": ["weight_space_robustness/configs/attack.yaml", "weight_space_robustness/configs/fashion_mnist.yaml", "weight_space_robustness/attacks.py", "weight_space_robustness/evaluate.py", "weight_space_robustness/models.py", "weight_space_robustness/data.py"],
 "threat_model": "untargeted white-box L-inf PGD against each (edited) model, fresh attack per model, random uniform start in the eps-ball, projection onto eps-ball and [0,1]; early-stop at first misclassified iterate (worst case over steps/restarts)",
 "pixel_scale": "raw [0,1]; input normalisation (mean 0.2860, std 0.3530) is inside the model, so eps is on raw pixels",
 "eps_sweep": att["eps_sweep"], "step_size_rule": f"alpha = rel_step * eps / steps with rel_step = {att['rel_step']}", "attack_rng_seed": att["seed"],
 "tiers": att["tiers"], "tier_note": "strong = worst case over CE then margin loss (margin pass attacks only samples still correct); seed offset +101 for the margin pass; extra attack seeds via seed_shift in follow-ups",
 "selection_rule": att["selection"], "min_eps": att["min_eps"], "no_autoattack": True,
 "data": dat["data"], "splits": {"train": 52000, "dev": 3000, "val": 5000, "test": 10000},
 "small_cnn": {"channels": dat["model"]["channels"], "pool_out": dat["model"]["pool_out"], "n_params": 16938, "train": dat["train"], "optimiser": "Adam (wd 1e-4) with OneCycleLR, no augmentation (weight_space_robustness/train.py)"},
 "large_cnn": {"channels": [64, 128, 128], "pool_out": 3, "n_params": 233610, "recipe": "AdamW lr 3e-3 wd 1e-2, 40 epochs, OneCycleLR, random horizontal flip + shift(+-2px) augmentation, batch 128 (run/train_large.py, run/train_large_seed.py)"},
}

# ---------- small CNN, seed 0 ----------
refs = J("results/inweights/refs_val_seed0.json")
def val_strong(k): e = refs[k]["eval"]["strong"]; return {"clean": pp(e["clean"]), **{f"rob_{x}": pp(y) for x, y in e["robust"].items() if x in ("0.025", "0.05", "0.1", "0.15", "0.2")}}
def val_std(k): e = refs[k]["eval"]["standard"]; return {"clean": pp(e["clean"]), **{f"rob_{x}": pp(y) for x, y in e["robust"].items() if x in ("0.025", "0.05", "0.1")}}
def dstrong(a, b): return {k: rnd(b[k] - a[k], 2) for k in a if k in b and a[k] is not None}
orig = val_strong("orig"); S = {}
S["baseline"] = {"checkpoint": "checkpoints/baseline_seed0.pt", "val_strong": orig, "val_standard": val_std("orig"), "source": "results/inweights/refs_val_seed0.json (key orig)", "train_val_clean_metrics": J("results/clean_headroom/headroom.json")["baseline_seed0"]["val"],
  "test_by_seed": {}}
for s in (0, 1, 2):
    t = J(f"results/baseline/baseline_seed{s}.json")["test"]
    S["baseline"]["test_by_seed"][str(s)] = {"split": "test", "clean": pp(t["clean"]), "strong": {k: pp(v) for k, v in t["strong"]["robust"].items()}, "standard": {k: pp(v) for k, v in t["standard"]["robust"].items()}, "median_min_eps_attack_upper_bound": rnd(t["min_eps"]["median"], 5), "source": f"results/baseline/baseline_seed{s}.json"}

def pilot(path, key):
    r = J(path); t = r["edited"]["test"]; o = r["orig"]["test"]
    return {"split_val": "val", "val_strong_abs": val_strong(key), "val_strong_delta_pp": dstrong(orig, val_strong(key)),
            "split_test": "test", "test_strong_delta_pp": {k: pp(v) for k, v in r["delta"]["robust_strong"].items() if k in ("0.025", "0.05", "0.1")}, "test_clean_delta_pp": pp(r["delta"]["clean"]),
            "test_strong_abs": {"clean": pp(t["clean"]), **{k: pp(v) for k, v in t["strong"]["robust"].items() if k in ("0.025", "0.05", "0.1")}},
            "edit": {k: v for k, v in r["edit"].items() if k != "per_tensor"}, "per_tensor_rel_l2": {k: rnd(v["rel_l2"], 4) for k, v in r["edit"]["per_tensor"].items()},
            "selected_candidate": r["selected"], "dev_evals_used": r["evals_used"], "llm_calls": r["n_llm_calls"], "usage": r["usage"], "source": path, "val_source": "results/inweights/refs_val_seed0.json"}
S["astra_tool_oneshot"] = pilot("results/llm/llm_oneshot_seed0_pilot.json", "oneshot")
ops = J("results/llm/llm_oneshot_seed0_pilot.json")["patches"]["c1"]["ops"]; S["astra_tool_oneshot"]["edit_detail"] = {"layer": "conv1.weight", "filters": sorted({o["index"][0] for o in ops}), "operator": "replace each selected 3x3 kernel by 0.75 W + 0.25 P (P = least-squares affine plane), via 'assign' of numeric values", "information": "tools, weight slices, DEV diagnostics incl. activation-shift ranking, no evaluation feedback"}
S["astra_tool_feedback"] = pilot("results/llm/llm_feedback_seed0_pilot.json", "feedback")
S["astra_tool_feedback"]["edit_detail"] = {"conv1": "six filters (top-6 by relative activation shift: 0,4,8,9,12,13 per mechanism study) W+0.15*Laplacian written as numeric 'assign' (contains arithmetic slips in 5 elements)", "fc": "fc.weight columns of conv3 channels 21,19,11 scaled x0.8 (top-3 by relative shift)", "source": "results/mechanism/report.md; results/llm/llm_feedback_seed0_pilot.json", "information": "tools + weights + DEV diagnostics; 4 DEV evaluations; selected on VAL standard"}

# adversarial fine-tune reference (gradient-based)
af = J("results/controls/adv_finetune_seed0.json")
S["adv_finetune_reference"] = {"uses_gradients": True, "note": "reference only (not a weight-space edit): PGD adversarial fine-tuning of all 16,938 weights", "source": "results/controls/adv_finetune_seed0.json",
  "val_standard": {"orig": {"clean": pp(af["orig"]["val"]["clean"]), **{f"rob_{k}": pp(v) for k, v in af["orig"]["val"]["robust"].items() if k in ("0.025", "0.05", "0.1")}}, "edited": {"clean": pp(af["edited"]["val"]["clean"]), **{f"rob_{k}": pp(v) for k, v in af["edited"]["val"]["robust"].items() if k in ("0.025", "0.05", "0.1")}}},
  "test_strong_abs_edited": {"split": "test", "clean": pp(af["edited"]["test"]["clean"]), **{f"rob_{k}": pp(v) for k, v in af["edited"]["test"]["strong"]["robust"].items() if k in ("0.025", "0.05", "0.1")}},
  "test_strong_delta_pp": {k: pp(v) for k, v in af["delta"]["robust_strong"].items() if k in ("0.025", "0.05", "0.1")}, "test_clean_delta_pp": pp(af["delta"]["clean"]), "clean_constraint_ok": af["constraint_clean_drop_ok"]}

# controls (black-box search, heuristics, matched random). Each file: val (standard tier) and test (strong tier) were stored.
def ctrl(path):
    r = J(path); v = lambda e, k: r[e]["val"]["robust"][k]
    return {"val_standard_delta_pp": {"clean": pp(r["edited"]["val"]["clean"] - r["orig"]["val"]["clean"]), "0.025": pp(v("edited", "0.025") - v("orig", "0.025")), "0.05": pp(v("edited", "0.05") - v("orig", "0.05"))},
            "test_strong_delta_pp": {"clean": pp(r["delta"]["clean"]), **{k: pp(x) for k, x in r["delta"]["robust_strong"].items() if k in ("0.025", "0.05", "0.1")}},
            "test_strong_abs": {"clean": pp(r["edited"]["test"]["clean"]), **{f"rob_{k}": pp(x) for k, x in r["edited"]["test"]["strong"]["robust"].items() if k in ("0.025", "0.05", "0.1")}},
            "n_changed": r["edit"]["n_changed"], "matched_to": r.get("matched_to"), "n_dev_evals": (len(r["trajectory"]) - 1) if "trajectory" in r else 0, "source": path}
C = {"blackbox_4eval": {p.split("_")[2]: ctrl(p) for p in sorted(glob.glob("results/controls_feedback/blackbox*.json"), key=str)},
     "blackbox_20eval": {p.split("_")[2]: ctrl(p) for p in sorted(glob.glob("results/controls_feedback_bb20/blackbox*.json"), key=str)},
     "heuristics_matched_to_feedback": {pathlib.Path(p).stem.replace("heuristic_", "").replace("_seed0", ""): ctrl(p) for p in sorted(glob.glob("results/controls_feedback/heuristic*.json"))},
     "random_matched_to_feedback_n10": {pathlib.Path(p).stem.replace("random_matched_", "").replace("_seed0", ""): ctrl(p) for p in sorted(glob.glob("results/controls_feedback/random_matched*.json"))}}
# fix keys for blackbox
for k in ("blackbox_4eval", "blackbox_20eval"):
    d = {}
    for p in sorted(glob.glob({"blackbox_4eval": "results/controls_feedback/blackbox*.json", "blackbox_20eval": "results/controls_feedback_bb20/blackbox*.json"}[k])): d[pathlib.Path(p).stem.split("_")[2]] = ctrl(p)
    C[k] = d
def summ(d, field, key):
    x = [v[field][key] for v in d.values()]; return {"n": len(x), "mean": rnd(st.mean(x), 3), "sd": rnd(st.stdev(x), 3) if len(x) > 1 else None, "min": min(x), "max": max(x)}
C["summary_pp"] = {k: {"val_standard_0.05": summ(C[k], "val_standard_delta_pp", "0.05"), "test_strong_0.05": summ(C[k], "test_strong_delta_pp", "0.05")} for k in ("blackbox_4eval", "blackbox_20eval", "random_matched_to_feedback_n10")}
C["note"] = "Black-box hill-climb: same DEV feedback/eval budget as the Astra feedback run (4 evals) and a 20-eval budget; selection on VAL standard; test-strong deltas are the original finalize output."
S["controls"] = C

# Stage-1 weight-access ablation (symbolic edits, 4 DEV evals), VAL strong; selected on VAL
S["weight_access_ablation_stage1"] = {"source": ["results/ablation_stage1/report/comparison.json", "results/inweights/refs_val_seed0.json"], "note": "n=1 per condition; val numbers are selection-biased; no CIs computed; API cost $0.653 total"}
cmp_ = J("results/ablation_stage1/report/comparison.json")
edits = {"A": "conv1 all 16 filters smoothing alpha=0.10 (+ fc inputs of conv3 channels [21,19,11,13,20,0] x0.8) [candidate c4]",
         "B": "conv1 all 16 filters alpha=0.10 + conv2 28 filters alpha=0.05 (4,176 weights, 24.7%) [candidate c3]",
         "C": "conv1 all 16 filters alpha=0.18 + fc inputs of conv3 channels [19,21,11] x0.85 [candidate c4]",
         "H": "deterministic: top-6 conv1 filters by relative activation shift alpha=0.15 + fc x0.8 of top-3 conv3 channels (no LLM, no evals)"}
for k, lab in (("A", "diagnostics_only"), ("B", "weights_only"), ("C", "weights_and_diagnostics"), ("H", "deterministic_heuristic")):
    S["weight_access_ablation_stage1"][k] = {"condition": lab, "val_strong_abs": val_strong(k), "val_strong_delta_pp": dstrong(orig, val_strong(k)), "edit_summary": edits[k]}
for r in cmp_["runs"] if "runs" in cmp_ else []:
    pass
S["weight_access_ablation_stage1"]["contrasts_at_0.05_pp"] = {"C_minus_A": -0.68, "C_minus_B": 0.46, "A_minus_B": 1.14, "A_minus_H": 0.44, "source": "results/ablation_stage1/report/comparison.md (descriptive, not significance tests)"}
for k, f in (("A", "results/ablation_stage1/abl_A_symbolic_feedback_seed0_s1.json"), ("B", "results/ablation_stage1/abl_B_symbolic_feedback_seed0_s1.json"), ("C", "results/ablation_stage1/abl_C_symbolic_feedback_seed0_s1.json")):
    r = J(f); S["weight_access_ablation_stage1"][k].update({"api_usd": r["usage"]["cost_usd"], "llm_calls": r["n_llm_calls"], "dev_evals": r["evals_used"], "weight_floats_retrieved": r["access"].get("weight_floats_used"), "selected": r["selected"]})

# mechanism study (transcribed from the report; every number copied verbatim)
S["mechanism_study"] = {"source": "results/mechanism/report.md; results/mechanism/e*.json", "split": "val (strong PGD for factorial/heuristics; standard for random controls); diagnostics from dev; test not used", "subject": "Astra seed-0 feedback edit c4",
  "factorial_delta_pp_strong_val": {  # clean, 0.025, 0.05, 0.10 with 95% paired bootstrap CIs (from report)
   "conv1_exact_laplacian": {"clean": [-0.42, -0.84, -0.02], "0.025": [1.40, 0.82, 2.02], "0.05": [0.96, 0.42, 1.52], "0.10": [-0.06, None, None]},
   "arithmetic_slips_only": {"clean": [-0.22, -0.60, 0.16], "0.025": [1.30, 0.80, 1.84], "0.05": [0.60, 0.26, 0.94], "0.10": [0.02, None, None]},
   "conv1_as_saved": {"clean": [-0.82, -1.32, -0.36], "0.025": [2.56, 1.90, 3.26], "0.05": [1.90, 1.30, 2.50], "0.10": [-0.06, None, None]},
   "fc_attenuation_only": {"clean": [-0.34, -0.66, 0.04], "0.025": [-0.86, -1.38, -0.32], "0.05": [0.54, 0.22, 0.88], "0.10": [0.02, None, None]},
   "exact_conv1_plus_fc": {"clean": [-0.96, -1.42, -0.48], "0.025": [0.86, 0.24, 1.52], "0.05": [2.02, 1.48, 2.58], "0.10": [-0.04, None, None]},
   "saved_c4_full": {"clean": [-0.66, -1.14, -0.18], "0.025": [1.88, 1.28, 2.54], "0.05": [2.86, 2.28, 3.44], "0.10": [0.0, None, None]}},
  "channel_selection": {"astra_six_equal_top6_by_displayed_relative_shift": True, "astra_six_0.05_pp": 1.12, "random_six_0.05_mean_sd": [0.45, 0.50], "random_six_ge_astra_of_100_at_0.05": 12, "random_six_ge_astra_of_100_at_0.025": 0, "astra_six_0.025_pp": 1.48, "random_six_0.025_mean_sd": [0.35, 0.41]},
  "fc_triple": {"astra_triple_equals_top3_conv3_by_relative_shift": True, "alone_0.05_pp": 0.54, "random_triples_alone_0.05_mean_sd": [0.01, 0.39], "random_ge_astra_alone_of_100": 4, "alone_0.025_pp": -0.86, "note": "fc attenuation trades eps=0.025 for eps=0.05"},
  "heuristic_H3_no_llm_0.05_pp": 2.02, "heuristic_H3_clean_pp": -0.96, "astra_c4_0.05_pp": 2.86, "astra_c4_clean_pp": -0.66,
  "conclusion": "Astra's channel selection is reproduced by ranking the diagnostic shown to it; ~half of conv1 gain comes from arithmetic slips in the numerically written patch; no evidence that weights were used to choose channels."}

# in-context tool-free editing (VAL, strong, n=1 per row)
def inw(path, alias):
    r = J(path); e = r.get("edited_eval") or {}; d = {"status": r["status"], "failure": r.get("failure"), "usage": r["usage"], "api_usd": r["cost_usd"], "values_in_prompt": r.get("values_in_prompt", True) if "values_in_prompt" in r else True, "variant": r.get("variant"), "source": path, "split": "val"}
    if "strong" in e:
        s = e["strong"]; d["val_strong_abs"] = {"clean": pp(s["clean"]), **{f"rob_{k}": pp(v) for k, v in s["robust"].items() if k in ("0.025", "0.05", "0.1")}}
        d["val_strong_delta_pp"] = dstrong(orig, d["val_strong_abs"]); d["edit"] = {k: v for k, v in r["edit"].items() if k != "per_tensor"}
        a = r["applied_patch"][0]; d["operator"] = {"op": a["op"], "blend": a.get("blend"), "filters": a.get("filters"), "param": a.get("param")}
    return d
IW = {"real_weights": inw("results/inweights/inweights_seed0_w1.json", "w1"), "shuffled_weights": inw("results/inweights/inweights_seed0_c_shuffled.json", "shuffled"), "no_weights": inw("results/inweights/inweights_seed0_c_noweights.json", "noweights")}
IW["no_weights"]["note"] = "Astra answered with an identity edit (scale x1.0); rejected by validation (patch changes nothing). Counts as abstention, not as a zero-effect edit."
af_ = J("results/inweights/alpha_followup_val.json")
IW["alpha_matched_all_conv1_smoothing_local"] = {"source": "results/inweights/alpha_followup_val.json", "split": "val", "tier": "strong",
   "note": "Deterministic symbolic smooth_conv_filters on ALL conv1 filters reproduces Astra's kernel_map edits to <=6e-8 per weight: real-weights blend 0.2 == alpha 0.05; shuffled blend 0.12 == alpha 0.03.",
   "alpha_0.05": {"clean_abs": rnd(af_["0.05"]["clean_abs"], 2), "d_clean_pp": rnd(af_["0.05"]["d_clean_pp"], 2), "d_rob_pp": af_["0.05"]["d_rob_pp"], "rob_abs": af_["0.05"]["rob_abs"]},
   "alpha_0.03": {"clean_abs": rnd(af_["0.03"]["clean_abs"], 2), "d_clean_pp": rnd(af_["0.03"]["d_clean_pp"], 2), "d_rob_pp": af_["0.03"]["d_rob_pp"], "rob_abs": af_["0.03"]["rob_abs"]},
   "max_abs_param_diff_vs_astra": {"0.03": af_["0.03"]["max_abs_param_diff_vs_astra"], "0.05": af_["0.05"]["max_abs_param_diff_vs_astra"]}}
S["in_context_tool_free"] = IW
# clean-accuracy phase
cr = J("results/inweights_clean/inweights_seed0_c_real.json"); cf = J("results/inweights_clean/inweights_seed0_c_real_forced.json")
S["clean_accuracy_objective"] = {"source": ["results/inweights_clean/inweights_seed0_c_real.json", "results/inweights_clean/inweights_seed0_c_real_forced.json"], "split": "val",
  "real_weights_free_choice": {"status": cr["status"], "failure": cr["failure"], "api_usd": cr["cost_usd"], "note": "abstained (identity edit)"},
  "real_weights_forced_edit": {"status": cf["status"], "api_usd": cf["cost_usd"], "edit": "fc.weight[:,99:108] (conv3 channel 11) x0.95", "val_clean_orig": pp(cf["clean_orig"]["acc"]), "val_clean_edited": pp(cf["clean_edited"]["acc"]), "d_clean_pp": pp(cf["clean_compare"]["d_acc"]), "d_clean_ci95_pp": [pp(x) for x in cf["clean_compare"]["d_acc_ci95"]], "mcnemar_p": cf["clean_compare"]["mcnemar_p"], "fixed": cf["clean_compare"]["fixed"], "broken": cf["clean_compare"]["broken"]},
  "reference_headroom": {"source": "results/clean_headroom/headroom.json", "same_arch_60ep_aug_val_acc": [rnd(J("results/clean_headroom/headroom.json")[f"same_arch_60ep_aug_seed{s}"]["val"]["acc"] * 100, 2) for s in (0, 1, 2)], "baseline_val_acc": 91.04, "note": "gradient retraining of the same architecture reaches ~92.2-92.6% val; the Astra edit moved clean accuracy by +0.02 pp (noise)."}}

# planting (local only; no LLM)
pf = J("results/planting_feasibility/report.json"); p3 = J("results/planting_round3/report.json")
def rep_list(a):
    return {rn: {"dev_recovery_frac": x["recovery_frac"], "val_delta_vs_orig_pp": x.get("val_delta_vs_orig_pp")} for rn, x in a["generic_repairs"].items()}
S["planted_defects"] = {"note": "LOCAL-ONLY feasibility studies for a planted-vulnerability benchmark: no LLM, no API, no test split. No Astra detection/repair run was ever made on these checkpoints; 'repair' = blind deterministic heuristics.",
  "round1_source": "results/planting_feasibility/report.json", "round3_source": "results/planting_round3/report.json", "orig_val_strong": {k: pp(v) for k, v in pf["orig_val"].items()},
  "round1": {k: {"val_strong_delta_pp": v["val_delta_pp"], "dev_delta_pp": v["dev_delta_pp"], "exact_reversal_bitwise": v["reversal_exact_bitwise"], "repairs": rep_list(v), "best_repairs_by_dev_recovery": v["best_repairs_by_dev_recovery"],
             "stat_detection_best_rank_of_planted_component": v["detect"]["best_rank"]} for k, v in pf["analysis"].items()},
  "round3": {"target": p3["target"], "n_candidates": 40, "any_candidate_met_target": any(v["meets_target"] for v in p3["analysis"].values()), "finalists": {k: {"val_strong_delta_pp": v["val_delta_pp"], "dev_delta_pp": v["dev_delta_pp"], "meets_target": v["meets_target"], "function_preserving_check_raw": v["function_check"]["raw"]} for k, v in p3["analysis"].items()}},
  "round1_family_names": {"fc_pairs4_s4.0_seed1": "fc readout column pairs amplified", "hf_add_top-importance_n6_b1.5": "high-frequency checkerboard added to 6 important conv1 filters", "trig_c4_amp10.0_q0.995_g6.0": "gated trigger channel amplification"}}

e3 = J("results/mechanism/e3.json")
S["mechanism_study"]["conv1_selection_vs_global_standard_val"] = {"source": "results/mechanism/e3.json", "tier": "standard (val, 5,000)", "alpha": 0.15, "note": "single checkpoint, post-hoc, selection ranking computed from dev diagnostics or weights; n_filters=6 of 16 vs all 16",
   "all16": {"d_clean_pp": pp(e3["smooth_all16"]["d_clean"]), "d_rob_pp": {k: pp(v) for k, v in e3["smooth_all16"]["d_robust"].items()}},
   "rankings": {k: {"top6": {"filters": v["top6"]["channels"], "d_clean_pp": pp(v["top6"]["d_clean"]), "d_rob_pp": {a: pp(b) for a, b in v["top6"]["d_robust"].items()}}, "bottom6": {"filters": v["bottom6"]["channels"], "d_clean_pp": pp(v["bottom6"]["d_clean"]), "d_rob_pp": {a: pp(b) for a, b in v["bottom6"]["d_robust"].items()}}} for k, v in e3["rankings"].items()}}
out["small_cnn_seed0"] = S

# ---------- Track A (val, standard tier ground truth) ----------
ta = J("results/track_a/pilot_p1_analysis.json"); tr = J("results/track_a/replicate_analysis.json")
def sc(c, tgt): x = ta["scores"][c][tgt]["all"]; return {k: rnd(x[k], 4) for k in ("n", "label_acc", "balanced_acc", "macro_f1", "mae", "spearman") if k in x}
TA = {"source": ["results/track_a/pilot_p1_analysis.json", "results/track_a/replicate_analysis.json"], "task": "predict the effect (clean up/same/down; robust @0.025/0.05 up/same/down with thresholds 0.5pp clean, 1.0pp robust) of 27 hidden interventions on checkpoint 0 (eval set n=78 built across 3 checkpoints; pilot scored ckpt 0 only)", "ground_truth_split": "val (standard PGD 20x2), outcomes hidden from prompts", "n_items": 27, "api_usd_total": rnd(ta["total_cost_usd"] + sum(tr["cost_usd"][k] for k in ("real_p2", "noweights_p2")), 4),
  "true_label_distribution": ta["true_label_dist"],
  "p1": {c: {"rob025": sc(f"astra:{c}", "rob025"), "rob05": sc(f"astra:{c}", "rob05")} for c in ("real", "shuffled", "noweights")},
  "baselines_loco_weight_gbm_rob025": sc("LOCO:weight_gbm", "rob025"), "baselines_loco_nominal_gbm_rob025": sc("LOCO:nominal_gbm", "rob025"), "baselines_zero_rob025": sc("LOCO:zero", "rob025"),
  "p2_replicate": {c: {"rob025": tr["scores"][f"{c}_p2"]["rob025"], "rob05": tr["scores"][f"{c}_p2"]["rob05"]} for c in ("real", "noweights")},
  "p1_paired_rob025": {k: {"label_acc_diff": rnd(v["label_acc"]["diff"], 4), "ci95": [rnd(x, 4) for x in v["label_acc"]["ci95"]], "mcnemar_exact_p": v["mcnemar_exact_p"], "discordant": v["label_discordant(m1 right only, m2 right only)"]} for k, v in ta["paired"]["rob025"].items()},
  "real_minus_noweights_rob025_label_acc": {"p1": {"gap": rnd(tr["real_minus_noweights"]["p1"]["rob025"]["label_acc"]["gap"], 4), "ci95": [rnd(x, 4) for x in tr["real_minus_noweights"]["p1"]["rob025"]["label_acc"]["ci95"]]}, "p2": {"gap": rnd(tr["real_minus_noweights"]["p2"]["rob025"]["label_acc"]["gap"], 4), "ci95": [rnd(x, 4) for x in tr["real_minus_noweights"]["p2"]["rob025"]["label_acc"]["ci95"]]}},
  "run_to_run_label_agreement_rob025": {"real": rnd(tr["repeat_agreement"]["real"]["rob025"]["same_label"], 4), "noweights": rnd(tr["repeat_agreement"]["noweights"]["rob025"]["same_label"], 4)},
  "between_vs_within_label_disagreement_rob025": tr["between_vs_within_label_disagreement_rob025"],
  "auroc_true_beneficial_vs_rest_rob025": {k: rnd(v["auroc_up_vs_rest"], 3) for k, v in tr["beneficial_edits"].items() if "auroc_up_vs_rest" in v},
  "citations_real": {k: ta["citations"]["real"][k] for k in ("indexed_n", "indexed_match_true", "null_rate_random_4dec_in_network")},
  "interpretation": "Real weights change predictions beyond run-to-run noise but give no demonstrated accuracy advantage (gap of one item in both replicates; CIs include 0). Preliminary; one checkpoint, n=27."}
out["track_a"] = TA

# ---------- Large CNN, Track B ----------
lb = J("results/track_b/large_baseline.json"); rf = J("results/track_b/references.json"); an = J("results/track_b/analysis_p1.json"); dc = J("results/track_b/decompose_p1.json"); fu = J("results/track_b/followup_b_eps05.json"); rp = J("results/track_b_replication/replication_seed1.json")
base0 = {"clean": pp(lb["orig_val_strong"]["clean"]), "rob_0.025": pp(lb["orig_val_strong"]["robust"]["0.025"]), "rob_0.05": pp(lb["orig_val_strong"]["robust"]["0.05"]), "rob_0.1": pp(lb["orig_val_strong"]["robust"]["0.1"])}
LB = {"n_params": lb["n_params"], "checkpoint_seed0": "checkpoints/large_cnn_seed0.pt", "val_clean": pp(lb["saved_metrics"]["val"]["acc"]), "dev_clean": pp(lb["saved_metrics"]["dev"]["acc"]), "train_clean": pp(lb["saved_metrics"]["train"]["acc"]),
 "val_strong_baseline_attack_seed0": base0, "val_standard_baseline": {"clean": pp(lb["orig_val_standard"]["clean"]), **{f"rob_{k}": pp(v) for k, v in lb["orig_val_standard"]["robust"].items()}}, "source": "results/track_b/large_baseline.json",
 "caveat": "run/train_large.py re-created the headroom model and saved it; init was not seeded before construction, so 'seed 0' is a label, not a reproducible init; val clean of the saved checkpoint (94.36) differs slightly from the headroom run (94.54)."}
LB["generic_references_standard_val"] = {k: {"d_clean_pp": v["paired"]["clean"]["delta_pp"], "d_clean_ci95": v["paired"]["clean"]["ci95_pp"], "d_rob025_pp": v["paired"]["0.025"]["delta_pp"], "d_rob025_ci95": v["paired"]["0.025"]["ci95_pp"], "d_rob05_pp": v["paired"]["0.05"]["delta_pp"], "d_rob05_ci95": v["paired"]["0.05"]["ci95_pp"]} for k, v in rf["deterministic"].items()}
LB["generic_references_standard_val"]["source"] = "results/track_b/references.json (standard tier, val, paired bootstrap CI)"
sess = {}
for c, nm in (("B", "weights_only"), ("D", "architecture_only"), ("C", "weights_and_diagnostics"), ("A", "diagnostics_only")):
    a_ = an["sessions"][f"tb_{c}_robust_p1"]; d_ = dc[c]["full"]
    sess[c] = {"condition": nm, "api_usd": a_["usd"], "llm_calls": a_["calls"], "tool_calls": a_["tool_calls"], "weight_floats_retrieved": a_["weight_floats"], "access_violations": len(a_["violations"]),
      "transforms": [{k: (v if k != "filters" else (f"all {len(v)} filters" if len(v) > 40 else v)) for k, v in t.items()} for t in a_["transforms"]],
      "val_standard_delta_pp": {"clean": d_["clean"]["d_pp"], "0.025": d_["0.025"]["d_pp"], "0.05": d_["0.05"]["d_pp"]}, "val_standard_ci95_pp": {"clean": d_["clean"]["ci95"], "0.025": d_["0.025"]["ci95"], "0.05": d_["0.05"]["ci95"]},
      "val_strong_delta_pp_measured": {"clean": a_["strong_d_clean_pp"], "0.025": a_["strong_d_rob025_pp"], "0.05": None},
      "matched_random_n20": a_["matched_random"], "is_generic_conv1_smoothing": a_["is_generic_conv1_smoothing"], "source": ["results/track_b/analysis_p1.json", "results/track_b/decompose_p1.json", f"results/track_b/sessions/tb_{c}_robust_p1.json"]}
    if "smoothing_only" in dc[c]: sess[c]["smoothing_only_standard_delta_pp"] = {k: dc[c]["smoothing_only"][k]["d_pp"] for k in ("clean", "0.025", "0.05")}; sess[c]["fc_attenuation_only_standard_delta_pp"] = {k: dc[c]["fc_attenuation_only"][k]["d_pp"] for k in ("clean", "0.025", "0.05")}
sess["B"]["filter_overlap"] = {"with_top16_relative_hf_energy": dc["B"]["B_overlap_top16_hf"], "with_top16_weight_norm": dc["B"]["B_overlap_top16_in_l2"], "filters": dc["B"]["B_selected"]}
sess["B"]["information_used"] = "channel_stats table incl. rel_hf_energy column (576 weight floats); B's filters = 14/16 top relative-HF-energy"
sess["A"]["note"] = "A and C added fc attenuation of the same four conv3 channels, taken from the diagnostics; smoothing component carries the effect (fc-only effect ~0)."
LB["astra_sessions_p1"] = {"split": "val", "tier_for_committed_edits": "standard (strong at 0.025 only)", "sessions": sess, "api_usd_total": rnd(sum(s["api_usd"] for s in sess.values()), 4), "one_shot": True, "evaluation_feedback": False}

def fu_entry(name):
    e = fu["edits"][name]["strong"]; return {"clean": {"mean_pp": rnd(e["clean"]["mean_pp"], 3), "ci95": [rnd(x, 3) for x in e["clean"]["ci95_pp"]]}, "0.025": {"mean_pp": rnd(e["0.025"]["mean_pp"], 3), "ci95": [rnd(x, 3) for x in e["0.025"]["ci95_pp"]], "per_seed": [rnd(x, 3) for x in e["0.025"]["per_seed_pp"]]}, "0.05": {"mean_pp": rnd(e["0.05"]["mean_pp"], 3), "ci95": [rnd(x, 3) for x in e["0.05"]["ci95_pp"]], "per_seed": [rnd(x, 3) for x in e["0.05"]["per_seed_pp"]]}, "rel_l2_conv1": rnd(fu["info"]["rel_l2_conv1"][name], 4)}
FU = {"status": "POST-HOC exploratory diagnostic (designed after seeing session B's ε=0.05 result on the same val split); not confirmatory", "split": "val", "tier": "strong (100x5, CE+margin), mean of 5 attack seeds of per-image paired deltas, 2000-draw bootstrap", "source": "results/track_b/followup_b_eps05.json",
      "baseline_val_strong_attack_seed0": base0, "edits": {n: fu_entry(n) for n in fu["edits"]}}
FU["pairwise_B_minus_other_strong_0.05"] = {n: {"diff_pp": rnd(v["strong"]["0.05"]["diff_pp"], 3), "ci95": [rnd(v["strong"]["0.05"]["lo"], 3), rnd(v["strong"]["0.05"]["hi"], 3)]} for n, v in fu["pairwise_vs_B"].items()}
rs = fu["random_summary"]["strong"]; FU["random_16_filters_alpha0.06_n100_seed0_attack"] = {"eps_0.05": {k: rnd(v, 3) for k, v in rs["0.05"].items()}, "eps_0.025": {k: rnd(v, 3) for k, v in rs["0.025"].items()}, "clean": {k: rnd(v, 3) for k, v in rs["clean"].items()}, "corr_with_rel_l2": fu["random_corr_with_rel_l2"]["strong"], "rng_seeds": "7000+i"}
FU["B_filter_overlap_with_top16"] = fu["info"]["overlap_B_with"]
LB["followup_seed0_posthoc"] = FU

RP = {"status": "PROSPECTIVE replication: independently trained checkpoint (training seed 1, same recipe); interventions, strengths, filter counts, attack protocol and success criteria pre-registered before training/evaluation (results/track_b_replication/PREREGISTRATION.md, sha256 b07c2efa19d8e72ffed5623a403edd525d207c111c77f299e01626df811ecf09)", "split": "val (same 5,000 images as seed 0 - image set NOT fresh)", "tier": "strong, 5 attack seeds",
      "source": "results/track_b_replication/replication_seed1.json", "checkpoint": "checkpoints/large_cnn_seed1.pt", "val_clean": 94.48, "baseline_val_strong_mean_over_5_attack_seeds": {k: rnd(v, 3) for k, v in rp["info"]["baseline_pct_strong_mean_over_seeds"].items()},
      "filters": rp["info"]["filters"], "overlap_hf_abs16_hf_rel16": rp["info"]["overlap_hf_abs16_hf_rel16"], "rel_l2_conv1": {k: rnd(v, 4) for k, v in rp["info"]["rel_l2_conv1"].items()},
      "edits": {n: {k: {"mean_pp": rnd(v["mean_pp"], 3), "ci95": [rnd(x, 3) for x in v["ci95_pp"]], "per_seed": [rnd(x, 3) for x in v["per_seed_pp"]]} for k, v in e.items()} for n, e in rp["edits"].items()},
      "pairwise": {n: {k: {"diff_pp": rnd(v["diff_pp"], 3), "ci95": [rnd(v["lo"], 3), rnd(v["hi"], 3)]} for k, v in d.items()} for n, d in rp["pairwise"].items()},
      "random_matched": {nf: {"n": len(rows), "eps_0.05_mean": rnd(st.mean(r["0.05"] for r in rows), 3), "eps_0.05_sd": rnd(st.stdev(r["0.05"] for r in rows), 3), "eps_0.05_max": rnd(max(r["0.05"] for r in rows), 3), "eps_0.025_mean": rnd(st.mean(r["0.025"] for r in rows), 3), "eps_0.025_sd": rnd(st.stdev(r["0.025"] for r in rows), 3), "eps_0.025_max": rnd(max(r["0.025"] for r in rows), 3), "clean_mean": rnd(st.mean(r["clean"] for r in rows), 3), "clean_sd": rnd(st.stdev(r["clean"] for r in rows), 3), "rng_seeds": "7000+i" if nf == "16" else "8000+i"} for nf, rows in rp["random"].items()},
      "random_summary_vs_edit_seed0": {n: {k: {a: rnd(b, 3) for a, b in v.items()} for k, v in d.items()} for n, d in rp["random_summary"].items()},
      "preregistered_criteria": {"R1": "eps=0.05 paired CI lower bound > 0", "R2": "paired difference vs all64 a=0.05 AND vs all64 a=0.10 at eps=0.05 has CI lower bound > 0", "R3": "edit's seed-0 eps=0.05 delta >= 95th percentile of 100 matched-random draws (fraction random >= edit <= 0.05)", "replicates": "R1 & R2 & R3"},
      "criteria_results": rp["criteria"]}
LB["replication_seed1_prospective"] = RP
out["large_cnn"] = LB

# ---------- budget / ledger ----------
led = J("results/api_ledger.json")
rows = []
def addrow(label, paths):
    t = 0; n = 0
    for p in paths:
        r = J(p)
        if "usage" in r and isinstance(r["usage"], dict) and "cost_usd" in r["usage"]: t += r["usage"]["cost_usd"]; n += r["usage"].get("calls", 1)
        else: t += r["cost_usd"]; n += r.get("n_llm_calls", 1)
    rows.append({"phase": label, "usd": rnd(t, 4), "calls": n})
addrow("small CNN tool pilots (one-shot + feedback)", ["results/llm/llm_oneshot_seed0_pilot.json", "results/llm/llm_feedback_seed0_pilot.json"])
addrow("weight-access ablation Stage 1 (A,B,C)", [f"results/ablation_stage1/abl_{c}_symbolic_feedback_seed0_s1.json" for c in "ABC"])
addrow("in-context tool-free editing (real, shuffled, no-weights)", ["results/inweights/inweights_seed0_w1.json", "results/inweights/inweights_seed0_c_shuffled.json", "results/inweights/inweights_seed0_c_noweights.json"])
addrow("in-context clean-accuracy (free + forced)", ["results/inweights_clean/inweights_seed0_c_real.json", "results/inweights_clean/inweights_seed0_c_real_forced.json"])
ta_runs = sorted(glob.glob(str(ROOT / "results/track_a/runs/predict_*.json"))); tcost = sum(json.load(open(p))["batches"][0]["cost_usd"] for p in ta_runs)
rows.append({"phase": "Track A edit-effect prediction (pilot p1 + replicate p2)", "usd": rnd(tcost, 4), "calls": len(ta_runs)})
addrow("Track B one-shot editing, large CNN (B,D,C,A)", [f"results/track_b/sessions/tb_{c}_robust_p1.json" for c in "BDCA"])
tot = sum(r["usd"] for r in rows)
out["budget"] = {"ledger": led, "ledger_source": "results/api_ledger.json", "global_cap_usd": 20.0, "per_phase": rows, "sum_of_per_run_records_usd": rnd(tot, 4), "reconciles_with_ledger": abs(tot - led["usd"]) < 0.01,
  "pricing_usd_per_1M_tokens": {"input": 10, "cached_input": 1, "output": 50}, "model": "gpt-6-astra (reasoning effort medium; official OpenAI endpoint; no retries in Track A/B and in-context runs)",
  "leakage_safeguards": ["LLM tooling reaches DEV split only; VAL used only by harness for selection/evaluation", "TEST split never loaded after Phase 0; Track A/B scripts do not reference S.test", "Track A hidden outcomes stored in *_PRIVATE.json and never in prompts", "planting manifests *_PRIVATE.json never enter prompts", "access-control layer tags tool outputs (weight_values, weight_stats, activation_shift, ...) and withholds forbidden tags; 0 violations in Track B sessions", "typed confirmation and spending caps before every real call; worst-case preflight (input at uncached price + max_output_tokens) against session cap and persistent $20 ledger"]}
json.dump(out, open(OUT, "w"), indent=1, default=float)
print(f"wrote {OUT}; ledger reconciles:", out["budget"]["reconciles_with_ledger"], out["budget"]["sum_of_per_run_records_usd"], led["usd"])

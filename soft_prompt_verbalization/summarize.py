"""Build results/soft_prompt_verbalization.json from the raw outputs in runs/soft_prompt_verbalization/ (no model is loaded, no API is called).
  python -m soft_prompt_verbalization.summarize"""
import collections
import glob
import json
import math
import os

import numpy as np
import torch

from soft_prompt_verbalization import PKG, ROOT

PV_RUNS = f"{ROOT}/runs"
BEH = f"{ROOT}/results/behaviors"
OUT = PKG.parent / "results" / "soft_prompt_verbalization.json"
J = lambda p: json.load(open(p))
rel = lambda p: os.path.relpath(p, ROOT)
R = {"_note": "All values recomputed from the saved outputs named in each 'source' (paths relative to runs/soft_prompt_verbalization). "
              "CIs: Wilson for proportions, percentile bootstrap (10k, seed 0) over the stated cluster unit otherwise."}


def wilson(k, n, z=1.96):
    if n == 0: return [None, None]
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]

def boot(vals, B=10000, seed=0):
    v = np.asarray(vals, float); rng = np.random.default_rng(seed)
    m = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]

# ---------------------------------------------------------------- 1. z banks
bank = {}
for name, p in [("bank_829", f"{PV_RUNS}/zbank_lr0.03/bank.pt"), ("bank_views_512", f"{PV_RUNS}/zbank_views/bank.pt")]:
    recs = torch.load(p, map_location="cpu", weights_only=False)
    ea = np.array([r["eval_acc"] for r in recs])
    fam = collections.defaultdict(list)
    for r in recs: fam[r["family"]].append(r["eval_acc"])
    bank[name] = {"source": rel(p), "n_prompts": len(recs), "n_tasks": len({r["task"] for r in recs}),
                  "seeds": sorted({r["seed_idx"] for r in recs}), "mean_heldout_acc": round(float(ea.mean()), 4),
                  "n_ge_0.9": int((ea >= 0.9).sum()), "frac_ge_0.9": round(float((ea >= 0.9).mean()), 4),
                  "distinct_eval_acc_values": len(set(ea.tolist())), "min_nonzero_step": round(float(min(np.diff(sorted(set(ea.tolist()))))), 4),
                  "mean_train_acc": round(float(np.mean([r["train_acc"] for r in recs])), 4),
                  "mean_z_norm": round(float(np.mean([r["z_norm"] for r in recs])), 2),
                  "per_family": {k: {"n": len(v), "mean": round(float(np.mean(v)), 3), "n_ge_0.9": int(sum(x >= 0.9 for x in v))} for k, v in sorted(fam.items())},
                  "config": "Qwen2.5-1.5B-Instruct fp32, 16x1536 soft tokens, Adam lr 0.03, 500 steps, 6 balanced queries/step; eval = ~16 held-out INPUTS of the same function (proportional label split)"}
R["z_banks"] = bank

# ---------------------------------------------------------------- 2. decoders
dec = {}
def dec_block(path, label, splits):
    d = J(path); out = {"source": rel(path), "bank": d["args"].get("bank"), "mode": d["args"].get("mode"), "splits": {}}
    for s in splits:
        r = d["results"][s]; n = r["n_rows"]; k = round(r["decoded_exact"] * n); kf = round(r["decoded_family_acc"] * n)
        rows = d["rows"][s]
        out["splits"][s] = {"n_rows": n, "n_unique_tasks": len({x["task"] for x in rows}), "exact": r["decoded_exact"], "exact_k": k,
                            "exact_wilson95": wilson(k, n), "family_acc": round(r["decoded_family_acc"], 4), "family_k": kf,
                            "family_wilson95": wilson(kf, n), "param_mae": r["decoded_param_mae"],
                            "fidelity_decoded_STALE_1.5B_executor": r["desc_decoded"], "fidelity_oracle_STALE": r["desc_oracle"],
                            "fidelity_bare_STALE": r["bare"], "soft_z": r["soft_z"]} if "rows" in d and s in d["rows"] else {}
    return out
SPL = ["train_seen", "val", "heldout_seed", "heldout_param"]
dec["views_canonical_retrieval_ckpt (HEADLINE: 97/13/0)"] = dec_block(f"{PV_RUNS}/zdec_views_canonical_ret/eval_decoder_retrieval.json", "", SPL)
dec["step1_plain_decoder_829bank"] = dec_block(f"{PV_RUNS}/zdec_step1/eval.json", "", ["train_seen", "val", "heldout_seed", "heldout_param", "heldout_composition", "heldout_family"])
R["decoders"] = dec
ret = J(f"{PV_RUNS}/zdec_views_canonical_ret/eval_decoder_retrieval.json")
R["decoder_geometry_views_bank"] = {"source": rel(f"{PV_RUNS}/zdec_views_canonical_ret/eval_decoder_retrieval.json"),
    "raw_z_same_over_diff_distance": {s: round(v["ratio"], 4) for s, v in ret["geometry"]["raw_z"]["consistency"].items()},
    "raw_z_nn_retrieval_vs_chance": {s: [round(v["nn_retrieval"], 4), round(v["nn_chance"], 4)] for s, v in ret["geometry"]["raw_z"]["consistency"].items()},
    "canonical_same_over_diff_distance": {s: round(v["ratio"], 4) for s, v in ret["geometry"]["canon_z"]["consistency"].items()},
    "family_acc_raw_vs_canonical_chance": [ret["geometry"]["raw_z"]["family_acc"], ret["geometry"]["canon_z"]["family_acc"], ret["geometry"]["raw_z"]["family_chance"]],
    "ridge_param_mae_raw_gt_lt_range36": [ret["geometry"]["raw_z"]["ridge"]["gt"]["mae"], ret["geometry"]["raw_z"]["ridge"]["lt"]["mae"]]}
s1 = J(f"{PV_RUNS}/zdec_step1/eval.json")["geometry"]["raw_z"]
R["geometry_829bank"] = {"source": rel(f"{PV_RUNS}/zdec_step1/eval.json"),
    "same_over_diff_distance_by_split": {s: round(v["ratio"], 4) for s, v in s1["consistency"].items()},
    "nn_retrieval_vs_chance": {s: [round(v["nn_retrieval"], 4), round(v["nn_chance"], 4)] for s, v in s1["consistency"].items()},
    "family_acc_vs_chance": [round(s1["family_acc"], 4), round(s1["family_chance"], 4)]}
# ---------------------------------------------------------------- 3. behaviour benchmark (small vocab)
sc = J(f"{BEH}/large_scores.json")["scores"]; beh = list(sc)
sp = {(r["n"], r["behaviour"]): r for r in J(f"{BEH}/large_soft_prompt.json")["rows"]}
rep = J(f"{BEH}/large_scores_rep.json")["scores"]
Ns = [64, 128, 256, 512, 1024]; tab = {}
for n in Ns:
    s = [sp[(n, b)]["test_agree"] for b in beh]; d = [sc[b][f"propose_{n}"] for b in beh]; c = [sc[b][f"constant_{n}"] for b in beh]
    diff = [x - y for x, y in zip(s, d)]
    e = {"soft_prompt": float(np.mean(s)), "soft_ci": boot(s), "desc_1sample": float(np.mean(d)), "desc_ci": boot(d),
         "constant": float(np.mean(c)), "diff": float(np.mean(diff)), "diff_ci": boot(diff),
         "wins_losses_ties": [sum(x > 0 for x in diff), sum(x < 0 for x in diff), sum(x == 0 for x in diff)]}
    if n in (256, 512, 1024):
        per_b = [np.mean([sc[b][f"propose_{n}"]] + [rep[b][f"propose_{n}_s{k}"] for k in range(4)]) for b in beh]
        e["desc_5sample_mean"] = float(np.mean(per_b)); e["desc_5sample_ci"] = boot(per_b)
        e["desc_sample_means"] = [float(np.mean([sc[b][f"propose_{n}"] for b in beh]))] + [float(np.mean([rep[b][f"propose_{n}_s{k}"] for b in beh])) for k in range(4)]
        dd = [x - y for x, y in zip(s, per_b)]; e["diff_vs_5sample"] = float(np.mean(dd)); e["diff_vs_5sample_ci"] = boot(dd)
    tab[n] = e
fits1024 = [np.mean([r["test_agree"] for r in J(f"{BEH}/{f}")["rows"] if r["n"] == 1024]) for f in
            ["large_soft_prompt.json", "large_soft_prompt_seedA.json", "large_soft_prompt_seedB.json", "large_soft_prompt_s41.json", "large_soft_prompt_s53.json"]]
R["behaviour_benchmark_small_vocab"] = {
    "sources": [rel(f"{BEH}/large_soft_prompt.json"), rel(f"{BEH}/large_scores.json"), rel(f"{BEH}/large_scores_rep.json")],
    "config": "target Qwen3.5-9B (13 behaviours, ground truth = target's own output); soft prompt: Qwen3-4B carrier, 16 tokens, Adam lr .03, 800 steps, single forward pass; description: gpt-6.1-sol proposer, Qwen3.5-4B+CoT executor; 128 test sentences/behaviour; unit of analysis = 13 behaviours",
    "by_N": {str(k): v for k, v in tab.items()},
    "soft_prompt_N1024_five_fits": [round(float(x), 4) for x in fits1024], "soft_N1024_five_fit_mean_sd": [float(np.mean(fits1024)), float(np.std(fits1024, ddof=1))],
    "bare_mean": float(np.mean([J(f"{BEH}/large_soft_prompt.json")["bare"][b] for b in beh])),
    "true_instruction_mean": float(np.mean([sc[b]["oracle"] for b in beh])), "executor_no_description_mean": float(np.mean([sc[b]["base"] for b in beh]))}

# ---------------------------------------------------------------- 4. large vocabulary, novel words
vf = sorted(glob.glob(f"{BEH}/vocab_soft_prompt*.json"))
fit_nov, fit_in, per_b_nov = {}, {}, collections.defaultdict(list)
for f in vf:
    rows = [r for r in J(f)["rows"] if r["n"] == 1024]
    if not rows: continue
    fit_nov[os.path.basename(f)] = float(np.mean([r["test_agree"] for r in rows])); fit_in[os.path.basename(f)] = float(np.mean([r["test_agree_in"] for r in rows]))
    for r in rows: per_b_nov[r["behaviour"]].append(r["test_agree"])
soft_b = [np.mean(v) for v in per_b_nov.values()]
def prog(path, src, key):
    d = collections.defaultdict(list)
    for r in J(path)["rows"]:
        if r["source"] == src and r["ran"] in ("True", True): d[r["behaviour"]].append(float(r[key]))
    return [np.mean(d[b]) for b in per_b_nov]
vs = J(f"{BEH}/vocab_scores.json")["scores"]
prose_b = [np.mean([vs[b]["propose_1024_s0"], vs[b]["propose_1024_s1"]]) for b in per_b_nov]
cmp = {"soft_prompt_8fit_mean": soft_b, "program_raw1024_told_new": prog(f"{BEH}/vocab_program_readout.json", "raw1024", "test_agree"),
       "short_prose_1024": prose_b, "program_raw1024_NOT_told": prog(f"{BEH}/vocab_program_readout_naive.json", "raw1024", "test_agree"),
       "program_from_z_readout_1024": prog(f"{BEH}/vocab_zreadout_programs.json", "z1024", "test_agree"),
       "program_from_target_labels_same_probes": prog(f"{BEH}/vocab_zreadout_programs.json", "t1024", "test_agree")}
vb = J(f"{BEH}/vocab_soft_prompt.json")["bare"]
extra = {"carrier_no_z": [vb[b] for b in per_b_nov], "true_instruction": [vs[b]["oracle"] for b in per_b_nov], "constant_label": [vs[b]["constant_1024"] for b in per_b_nov]}
cmp.update(extra)
vocab = {k: {"mean": float(np.mean(v)), "ci95_over_13_behaviours": boot(v)} for k, v in cmp.items()}
dif = [a - b for a, b in zip(cmp["soft_prompt_8fit_mean"], cmp["program_raw1024_told_new"])]
R["large_vocab_novel_words_N1024"] = {"sources": [rel(p) for p in vf] + [rel(f"{BEH}/vocab_program_readout.json"), rel(f"{BEH}/vocab_program_readout_naive.json"), rel(f"{BEH}/vocab_zreadout_programs.json"), rel(f"{BEH}/vocab_scores.json")],
    "n_test_sentences_per_behaviour": 128, "unit": "13 behaviours (CI over behaviours; all share one target model and one test set)",
    "per_fit_novel": {k: round(v, 4) for k, v in fit_nov.items()}, "per_fit_in_vocab": {k: round(v, 4) for k, v in fit_in.items()},
    "n_fits": len(fit_nov), "novel_mean_sd_range": [float(np.mean(list(fit_nov.values()))), float(np.std(list(fit_nov.values()), ddof=1)), min(fit_nov.values()), max(fit_nov.values())],
    "conditions": vocab, "soft_minus_program_told": {"mean": float(np.mean(dif)), "ci": boot(dif), "wins_losses": [sum(x > 0 for x in dif), sum(x < 0 for x in dif)]},
    "caveat": "programs/prose were told the test words are novel; soft prompt was not. Programs are 60-80 line word lists."}
# ---------------------------------------------------------------- 5. compositional gate
G = J(f"{ROOT}/results/zbank_gate/comp_teaching_q3_4b/rows.json")
soft = {(r["function_id"], r["n_examples"]): r["domain_acc"] for r in G if r["seed_idx"] == 0}
floor = {r["function_id"]: r["majority_label_fraction"] for r in G}; ids = sorted(floor)
RR = f"{ROOT}/results/learning_curve/"
arms = {k: J(RR + p + "/rows.json") for k, p in {"direct+grammar": "comp_teaching_sorted_qwen3_4b", "direct_grammar_greedy": "comp_teaching_grammar_qwen3_4b", "think+grammar": "comp_teaching_think_grammar_qwen3_4b"}.items()}
comp = {}
for n in (8, 12, 16, 32):
    byn = lambda rows: {r["function_id"]: r["domain_acc"] for r in rows if int(r["size"]) == n}
    s = [soft[(f, n)] for f in ids]; th = byn(arms["think+grammar"]); dr = byn(arms["direct_grammar_greedy"])
    comp[n] = {"floor": float(np.mean(list(floor.values()))), "soft": float(np.mean(s)), "soft_ci": boot(s),
               "think": float(np.mean([th[f] for f in ids])), "think_ci": boot([th[f] for f in ids]),
               "direct": float(np.mean([dr[f] for f in ids])), "direct_ci": boot([dr[f] for f in ids]),
               "soft_minus_think": float(np.mean([soft[(f, n)] - th[f] for f in ids])), "soft_minus_think_ci": boot([soft[(f, n)] - th[f] for f in ids]),
               "soft_exact_recovered": 0}
R["compositional_tier_gate"] = {"source": [rel(f"{ROOT}/results/zbank_gate/comp_teaching_q3_4b/rows.json"), rel(RR) + " (comp_teaching_*_qwen3_4b)"],
    "config": "Qwen3-4B carrier, 40 identifiable depth-2 rules, teaching support, domain accuracy over 301 inputs; unit = 40 functions; soft prompt seed 0, 500 steps",
    "by_N": {str(k): v for k, v in comp.items()}, "exact_recovery_soft_prompt": "0/40 at every N (not re-derived here)"}

# ---------------------------------------------------------------- 6. shared encoder / refinement
enc = {}
for f in sorted(glob.glob(f"{ROOT}/results/encoder/refine_*.json")):
    enc[os.path.basename(f)] = [{"tag": e["tag"], "agree_novel_held_random": e["fidelity"]["held_random"], "dist_ratio_held": e["dist_ratio_held"],
                                 "retrieval_top1": e["retrieval_held"]["top1"]} for e in J(f)]
can = J(f"{ROOT}/results/encoder/canonicalization.json")
R["shared_encoder"] = {"sources": [rel(f"{ROOT}/results/encoder/canonicalization.json")] + [rel(f) for f in sorted(glob.glob(f"{ROOT}/results/encoder/refine_*.json"))],
    "config": "Qwen3-4B carrier; 24 held-out behaviours (21 random + 3 composed), novel words, N=128; only aggregates were saved (no per-behaviour values), so no CI is available",
    "canonicalization": {k: {"agree_held_random_novel": v["fidelity"]["held_random"]["novel"], "dist_ratio_held": v["dist_ratio_held"], "retrieval_top1_held": v["retrieval_held"]["top1"]} for k, v in can.items() if isinstance(v, dict) and "fidelity" in v},
    "refinement": enc}

# ---------------------------------------------------------------- 7. executor ceiling
oracle = lambda p: {k.split(" [")[0]: v for k, v in J(p).get("runs", J(p)).items()}  # keys "model [dtype]" -> "model"
oc, oc0 = oracle(f"{PV_RUNS}/oracle_check/results_tight_fixed.json"), oracle(f"{PV_RUNS}/oracle_check/results.json")
R["executor_ceiling"] = {"source": [rel(f"{PV_RUNS}/oracle_check/results_tight_fixed.json"), rel(f"{PV_RUNS}/oracle_check/results.json")],
    "qwen2.5-1.5B_direct_applying_TRUE_rule": oc0["Qwen/Qwen2.5-1.5B-Instruct"]["direct"]["overall"],
    "qwen3.5-4B_CoT_640tok": oc["Qwen/Qwen3.5-4B"]["cot"]["overall"], "qwen3.5-9B_CoT": oc["Qwen/Qwen3.5-9B"]["cot"]["overall"],
    "n_predictions": 1040, "errors_4B": 2, "wilson95_4B": wilson(1038, 1040),
    "consequence": "every desc_* number in runs/zdec_* (read by Qwen2.5-1.5B) is stale; family/exact recovery and z-geometry are executor-independent"}

# ---------------------------------------------------------------- 8. Astra pilot
rows = J(f"{PV_RUNS}/wsp/pilot_v1/scored_rows.json"); led = J(f"{PV_RUNS}/wsp/pilot_v1/ledger.json")
ast = {}
for (cond, kind), g in sorted({(r["condition"], r["kind"]): None for r in rows}.items()):
    g = [r for r in rows if r["condition"] == cond and r["kind"] == kind and r.get("valid")]
    if g: ast[f"{cond}/{kind}"] = {"n": len(g), "exact_intended": sum(bool(r.get("exact_intended")) for r in g), "wilson95": wilson(sum(bool(r.get("exact_intended")) for r in g), len(g)),
                                     "agree_intended": (round(float(np.mean([r["agree_intended"] for r in g if r.get("agree_intended") is not None])), 3) if any(r.get("agree_intended") is not None for r in g) else None), "agree_induced": round(float(np.mean([r["agree_induced"] for r in g])), 3),
                                     "gain_over_majority_induced": round(float(np.mean([r["gain_induced"] for r in g])), 3), "mean_conf": round(float(np.mean([r.get("confidence") or 0 for r in g])), 3)}
R["astra_pilot"] = {"source": [rel(f"{PV_RUNS}/wsp/pilot_v1/scored_rows.json"), rel(f"{PV_RUNS}/wsp/pilot_v1/ledger.json"), rel(f"{PV_RUNS}/wsp/pilot_v1/score_stdout.txt")],
    "model": "gpt-6-astra, reasoning high, $10/M in, $50/M out (user-supplied)", "spend_usd": led["usd"], "calls": led["calls"], "tokens_in_out": [led["in"], led["out"]],
    "by_condition_kind": ast, "baselines_from_score_stdout (n=39 real z)": {"prior_default x>0": {"exact": 0, "agree_intended": 0.51}, "nn_retrieval": {"exact": 0, "agree_intended": 0.61}},
    "caveat": "n=8 matched real z (3 strata), n=2 for raw; descriptive only; underpowered for any static-signal claim"}

json.dump(R, open(OUT, "w"), indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o))
print("wrote", OUT)

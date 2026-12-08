"""Run-to-run variability of Astra on checkpoint 0: compares pilot p1 and replicate p2 for conditions real and noweights (same 27 items, same prompts). SCORER ONLY (opens hidden outcomes).
  python -m weight_space_robustness.run.track_a_replicate -> results/track_a/replicate_analysis.json"""
import json
import numpy as np
from scipy.stats import spearmanr, binomtest
from weight_space_robustness import predict as P
from weight_space_robustness.config import ROOT
from weight_space_robustness.interventions import label3, TAU_CLEAN, TAU_ROB
d = ROOT / "results/track_a"; items = json.loads((d / "eval_set_ckpt0.json").read_text())["items"]; ids = [i["id"] for i in items]; im = {i["id"]: i for i in items}
O = {o["id"]: o for o in json.loads((d / "hidden/outcomes_final_ckpt0_PRIVATE.json").read_text())["outcomes"] if not o.get("rejected")}
R = {(c, t): json.loads((d / "runs" / f"predict_{c}_{t}.json").read_text()) for c in ("real", "noweights") for t in ("p1", "p2")}
for k, r in R.items(): assert len(r["preds"]) == 27 and not r["issues"], k
T = {"clean": ("clean_delta_pp", "d_clean", TAU_CLEAN, "confidence_clean"), "rob025": ("robust025_delta_pp", "d_rob025", TAU_ROB, "confidence_robust"), "rob05": ("robust05_delta_pp", "d_rob05", TAU_ROB, None)}
true = {t: np.array([O[i][T[t][1]] for i in ids]) for t in T}; ORD = ["up", "same", "down"]
V = lambda c, rep, t, key=0: np.array([R[(c, rep)]["preds"][i][T[t][key]] for i in ids])
L = lambda x, tau: np.array([label3(v, tau) for v in x])
rng = np.random.default_rng(0); n = len(ids); out = {"cost_usd": {f"{c}_{t}": R[(c, t)]["total_cost_usd"] for (c, t) in R}, "usage": {f"{c}_{t}": R[(c, t)]["batches"][0]["usage"] for (c, t) in R}}
def m3(p, tt, tau):
    lp, lt = L(p, tau), L(tt, tau); pres = [c for c in ORD if (lt == c).any()]; s = P.score_arrays(p, tt, tau)
    return {"acc": s["label_acc"], "bal_acc": s["balanced_acc"], "macro_f1": s["macro_f1"], "mae": s["mae"], "spearman": s["spearman"], "up_found": int(((lp == "up") & (lt == "up")).sum()), "up_called": int((lp == "up").sum()), "up_true": int((lt == "up").sum()),
            "down_found": int(((lp == "down") & (lt == "down")).sum()), "pred_dist": {c: int((lp == c).sum()) for c in ORD}}
def clean_bin(p, tt):
    yp, yt = L(p, TAU_CLEAN) == "down", L(tt, TAU_CLEAN) == "down"; tp, tn, fp, fn = int((yp & yt).sum()), int((~yp & ~yt).sum()), int((yp & ~yt).sum()), int((~yp & yt).sum())
    return {"acc": (tp + tn) / n, "bal_acc": (tp / max(tp + fn, 1) + tn / max(tn + fp, 1)) / 2, "tp": tp, "tn": tn, "fp": fp, "fn": fn, "mae": float(np.abs(p - tt).mean()), "spearman": float(spearmanr(p, tt)[0])}
# 1. per condition, per replicate
out["scores"] = {f"{c}_{t}": {"rob025": m3(V(c, t, "rob025"), true["rob025"], TAU_ROB), "rob05": m3(V(c, t, "rob05"), true["rob05"], TAU_ROB), "clean_binary": clean_bin(V(c, t, "clean"), true["clean"])} for c in ("real", "noweights") for t in ("p1", "p2")}
# 2/3. repeat agreement + variability
def agree(a, b, tau):
    return {"same_label": float((L(a, tau) == L(b, tau)).mean()), "pearson": float(np.corrcoef(a, b)[0, 1]), "mean_abs_diff_pp": float(np.abs(a - b).mean()), "per_item_sd_pp": float(np.sqrt(np.mean((a - b) ** 2) / 2)), "max_abs_diff_pp": float(np.abs(a - b).max())}
out["repeat_agreement"] = {c: {t: agree(V(c, "p1", t), V(c, "p2", t), T[t][2]) for t in T} for c in ("real", "noweights")}
out["cross_condition_agreement"] = {rep: {t: agree(V("real", rep, t), V("noweights", rep, t), T[t][2]) for t in T} for rep in ("p1", "p2")}
out["confidence_variability"] = {c: {k: {"mean_p1": float(V(c, "p1", "rob025" if k == "confidence_robust" else "clean", 3).mean()), "mean_p2": float(V(c, "p2", "rob025" if k == "confidence_robust" else "clean", 3).mean()),
                                         "mean_abs_diff": float(np.abs(V(c, "p1", "rob025" if k == "confidence_robust" else "clean", 3) - V(c, "p2", "rob025" if k == "confidence_robust" else "clean", 3)).mean()),
                                         "pearson": float(np.corrcoef(V(c, "p1", "rob025" if k == "confidence_robust" else "clean", 3), V(c, "p2", "rob025" if k == "confidence_robust" else "clean", 3))[0, 1])} for k in ("confidence_robust", "confidence_clean")} for c in ("real", "noweights")}
# 4. real - noweights gap per replicate, with paired bootstrap CI
def gap(rep, t="rob025"):
    pr, pn, tt, tau = V("real", rep, t), V("noweights", rep, t), true[t], T[t][2]; f = lambda a, b, ix: P.score_arrays(a[ix], tt[ix], tau); full = np.arange(n); ga, gb = f(pr, pn, full), f(pn, pn, full); sa, sb = ga, f(pn, pn, full)
    res = {}
    boots = [(P.score_arrays(pr[ix], tt[ix], tau), P.score_arrays(pn[ix], tt[ix], tau)) for ix in (rng.integers(0, n, n) for _ in range(5000))]
    for k in ("label_acc", "balanced_acc", "macro_f1", "mae"):
        dd = np.array([a[k] - b[k] for a, b in boots]); res[k] = {"real": float(ga[k]), "noweights": float(P.score_arrays(pn, tt, tau)[k]), "gap": float(ga[k] - P.score_arrays(pn, tt, tau)[k]), "ci95": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]}
    c1, c2 = L(pr, tau) == L(tt, tau), L(pn, tau) == L(tt, tau); b, c = int((c1 & ~c2).sum()), int((~c1 & c2).sum()); res["discordant(real only right, nw only right)"] = [b, c]; res["mcnemar_p"] = float(binomtest(min(b, c), b + c, .5).pvalue) if b + c else 1.0
    return res
out["real_minus_noweights"] = {rep: {t: gap(rep, t) for t in ("rob025", "rob05")} for rep in ("p1", "p2")}
# averaged-over-replicates predictions (the ensemble of the 2 runs), gap
avg = lambda c, t: (V(c, "p1", t) + V(c, "p2", t)) / 2
out["avg_of_replicates"] = {c: {"rob025": m3(avg(c, "rob025"), true["rob025"], TAU_ROB), "clean_binary": clean_bin(avg(c, "clean"), true["clean"])} for c in ("real", "noweights")}
# 5. is the between-condition difference larger than the run-to-run difference? Per-item label-disagreement rates (rob025), paired bootstrap over items
tau = TAU_ROB; Lr = {(c, t): L(V(c, t, "rob025"), tau) for c in ("real", "noweights") for t in ("p1", "p2")}; Lt = L(true["rob025"], tau)
within = np.array([np.mean([Lr[(c, "p1")][k] != Lr[(c, "p2")][k] for c in ("real", "noweights")]) for k in range(n)])
between = np.array([np.mean([Lr[("real", t)][k] != Lr[("noweights", t)][k] for t in ("p1", "p2")]) for k in range(n)])
bb = [(between[ix].mean() - within[ix].mean()) for ix in (rng.integers(0, n, n) for _ in range(10000))]
out["between_vs_within_label_disagreement_rob025"] = {"within_condition(real1 vs real2, nw1 vs nw2)": float(within.mean()), "between_condition(real vs nw, same replicate)": float(between.mean()), "diff": float(between.mean() - within.mean()), "ci95": [float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))]}
we = np.array([np.mean([abs(V(c, "p1", "rob025")[k] - V(c, "p2", "rob025")[k]) for c in ("real", "noweights")]) for k in range(n)]); be = np.array([np.mean([abs(V("real", t, "rob025")[k] - V("noweights", t, "rob025")[k]) for t in ("p1", "p2")]) for k in range(n)])
bb = [(be[ix].mean() - we[ix].mean()) for ix in (rng.integers(0, n, n) for _ in range(10000))]
out["between_vs_within_abs_diff_pp_rob025"] = {"within": float(we.mean()), "between": float(be.mean()), "diff": float(be.mean() - we.mean()), "ci95": [float(np.percentile(bb, 2.5)), float(np.percentile(bb, 97.5))]}
accs = {k: out["scores"][k]["rob025"]["acc"] for k in out["scores"]}
out["observed_acc_run_to_run_change"] = {"real": accs["real_p2"] - accs["real_p1"], "noweights": accs["noweights_p2"] - accs["noweights_p1"], "gap_p1": accs["real_p1"] - accs["noweights_p1"], "gap_p2": accs["real_p2"] - accs["noweights_p2"]}
# 6. beneficial edits: which true-'up' items did each run call 'up'?
up = [k for k in range(n) if Lt[k] == "up"]
out["beneficial_edits"] = {f"{c}_{t}": {"true_up_ids": [ids[k] for k in up], "called_up_true_up": [ids[k] for k in up if Lr[(c, t)][k] == "up"], "called_up_not_true_up": [ids[k] for k in range(n) if Lr[(c, t)][k] == "up" and Lt[k] != "up"],
                                          "pred_values_on_true_up": [round(float(V(c, t, 'rob025')[k]), 2) for k in up], "mean_pred_on_true_up": float(V(c, t, "rob025")[up].mean()), "mean_pred_on_others": float(V(c, t, "rob025")[[k for k in range(n) if k not in up]].mean()),
                                          "auroc_up_vs_rest": float(__import__("sklearn.metrics", fromlist=["x"]).roc_auc_score([Lt[k] == "up" for k in range(n)], V(c, t, "rob025")))} for c in ("real", "noweights") for t in ("p1", "p2")}
out["beneficial_edits"]["up_family_subfamily"] = {ids[k]: [im[ids[k]]["family"], im[ids[k]]["subfamily"]] for k in up}
(d / "replicate_analysis.json").write_text(json.dumps(out, indent=1, default=float)); print("wrote replicate_analysis.json")

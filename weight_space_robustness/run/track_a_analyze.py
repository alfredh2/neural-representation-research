"""Analysis of the Track A pilot (checkpoint 0, 27 interventions, conditions real / shuffled / noweights). SCORER ONLY: this is the one place that opens the hidden outcome file.
  python -m weight_space_robustness.run.track_a_analyze --tag p1      -> results/track_a/pilot_{tag}_analysis.json (+ stdout summary)"""
import argparse, json, re, itertools
import numpy as np, torch
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from weight_space_robustness.config import load_config, ROOT
from weight_space_robustness import predict as P, predict_baselines as B
from weight_space_robustness.inweights import shuffle_state
from weight_space_robustness.interventions import label3, TAU_CLEAN, TAU_ROB
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="p1"); ap.add_argument("--ckpt", type=int, default=0); ap.add_argument("--boot", type=int, default=10000); a = ap.parse_args()
d = ROOT / "results/track_a"; C = ["real", "shuffled", "noweights"]; cfg = load_config()
items = json.loads((d / f"eval_set_ckpt{a.ckpt}.json").read_text())["items"]; ids = [i["id"] for i in items]; im = {i["id"]: i for i in items}
O = {o["id"]: o for o in json.loads((d / "hidden" / f"outcomes_final_ckpt{a.ckpt}_PRIVATE.json").read_text())["outcomes"] if not o.get("rejected")}; outs = [O[i] for i in ids]
runs = {v: json.loads((d / "runs" / f"predict_{v}_{a.tag}.json").read_text()) for v in C}
preds = {v: runs[v]["preds"] for v in C}
sd = {k: v.detach().cpu() for k, v in torch.load(ROOT / f"checkpoints/baseline_seed{a.ckpt}.pt", map_location="cpu")["state_dict"].items()}; shown = {"real": sd, "shuffled": shuffle_state(sd, 12345), "noweights": None}
T = {"clean": ("clean_delta_pp", "d_clean", TAU_CLEAN), "rob025": ("robust025_delta_pp", "d_rob025", TAU_ROB), "rob05": ("robust05_delta_pp", "d_rob05", TAU_ROB)}
true = {t: np.array([O[i][k] for i in ids]) for t, (_, k, _) in T.items()}
ORD = ["up", "same", "down"]
def vec(p, t): return np.array([p[i][T[t][0]] for i in ids])
def conf_mat(pred, tru, tau):
    lp, lt = [label3(v, tau) for v in pred], [label3(v, tau) for v in tru]; return [[sum(1 for x, y in zip(lt, lp) if x == r and y == c) for c in ORD] for r in ORD]
def metrics3(pred, tru, tau):
    r = P.score_arrays(pred, tru, tau); r["confusion_rows_true_cols_pred[up,same,down]"] = conf_mat(pred, tru, tau); return r
def bin_clean(pred, tru):                                  # decrease vs approximately unchanged (a predicted 'up' counts as 'not decrease')
    yp = np.array([label3(v, TAU_CLEAN) == "down" for v in pred]); yt = np.array([label3(v, TAU_CLEAN) == "down" for v in tru]); n = len(yt)
    tp, tn, fp, fn = int((yp & yt).sum()), int((~yp & ~yt).sum()), int((yp & ~yt).sum()), int((~yp & yt).sum())
    r = {"n": n, "n_true_down": int(yt.sum()), "n_pred_down": int(yp.sum()), "acc": (tp + tn) / n, "balanced_acc": np.mean([tp / max(tp + fn, 1), tn / max(tn + fp, 1)]) if 0 < yt.sum() < n else None, "tp": tp, "tn": tn, "fp": fp, "fn": fn,
         "majority_class_acc": max(yt.mean(), 1 - yt.mean()), "auroc_neg_pred_vs_down": float(roc_auc_score(yt, -np.asarray(pred))) if 0 < yt.sum() < n else None,
         "mae": float(np.abs(np.asarray(pred) - tru).mean()), "mae_zero": float(np.abs(tru).mean()), "spearman": float(spearmanr(pred, tru)[0]) if np.ptp(pred) > 0 else None}
    return r
# ---------- baselines for the same 27 items (trained on OTHER checkpoints / OTHER families; never on this checkpoint's final pool) ----------
sets = []
for cs in (0, 1, 2):
    sdc = {k: v.detach().cpu() for k, v in torch.load(ROOT / f"checkpoints/baseline_seed{cs}.pt", map_location="cpu")["state_dict"].items()}
    for role in ("explore", "final"):
        sets.append({"name": f"{role}{cs}", "ckpt": cs, "role": role, "items": json.loads((d / f"items_{role}_ckpt{cs}.json").read_text())["items"],
                     "outs": json.loads((d / "hidden" / f"outcomes_{role}_ckpt{cs}_PRIVATE.json").read_text())["outcomes"], "sd": sdc})
base = {"LOCO": B.run_baselines(sets, a.ckpt, "checkpoint")[1]}
lofo = {}
for fam in sorted({i["family"] for i in items}):
    _, r = B.run_baselines(sets, fam, "family")
    for b, pr in r.items(): lofo.setdefault(b, {}).update({k: v for k, v in pr.items() if k in im})
base["LOFO"] = lofo
BL = {f"{mode}:{b}": {i: pr[i] for i in ids} for mode, M in base.items() for b, pr in M.items()}
ALL = {**{f"astra:{v}": preds[v] for v in C}, **BL}
# ---------- 1. completeness / cost ----------
rep = {"completeness": {v: {"parsed": len(preds[v]), "n": len(ids), "issues": runs[v]["issues"], "response_status": runs[v]["batches"][0].get("response_status"), "incomplete_reason": runs[v]["batches"][0].get("incomplete_reason"),
                            "usage": runs[v]["batches"][0]["usage"], "cost_usd": runs[v]["total_cost_usd"], "est_input_tokens": runs[v]["est_input_tokens"][0]} for v in C}}
rep["total_cost_usd"] = round(sum(runs[v]["total_cost_usd"] for v in C), 5)
rep["true_label_dist"] = {t: {l: int(sum(label3(x, tau) == l for x in true[t])) for l in ORD} for t, (_, _, tau) in T.items()}
# ---------- 2. per-method scores ----------
def sub(sel_ids): return [ids.index(i) for i in sel_ids]
nt = [i for i in ids if im[i]["family"] != "near_null" and O[i]["max_tensor_rel_l2"] < 0.25]; tg = [i for i in ids if im[i]["family"] in ("chan_scale", "fc_head", "local_perturb")]
SUBS = {"all": ids, "nontrivial(mild, not near_null)": nt, "unit-targeted(chan_scale/fc_head/local_perturb)": tg}
rep["subsets"] = {k: len(v) for k, v in SUBS.items()}; rep["scores"] = {}
for m, pr in ALL.items():
    rep["scores"][m] = {}
    for t, (pk, tk, tau) in T.items():
        r = {}
        for sn, sids in SUBS.items():
            ix = sub(sids)
            if len(ix) < 4: continue
            p, tt = vec(pr, t)[ix], true[t][ix]
            if t == "clean": r[sn] = bin_clean(p, tt)
            else: r[sn] = metrics3(p, tt, tau) if t == "rob025" else P.score_arrays(p, tt, tau)
        if t != "clean":
            pc = np.array([pr[i]["confidence_robust"] for i in ids]) if not m.startswith(("LO",)) else None
            if pc is not None: r["all_calibration"] = P.score_arrays(vec(pr, t), true[t], tau, pc)
        rep["scores"][m][t] = r
    rep["scores"][m]["clean_3class_for_reference"] = P.score_arrays(vec(pr, "clean"), true["clean"], TAU_CLEAN)
# per-family (primary target) for the Astra conditions and best baseline
rep["by_family_rob025"] = {}
for fam in sorted({im[i]["family"] for i in ids}):
    ix = [k for k, i in enumerate(ids) if im[i]["family"] == fam]
    rep["by_family_rob025"][fam] = {"n": len(ix), "true_mean_abs_pp": float(np.abs(true["rob025"][ix]).mean()), **{m: {"label_acc": float(np.mean([label3(vec(pr, "rob025")[k], TAU_ROB) == label3(true["rob025"][k], TAU_ROB) for k in ix])), "mae": float(np.abs(vec(pr, "rob025")[ix] - true["rob025"][ix]).mean())} for m, pr in ALL.items() if m.startswith("astra") or m in ("LOCO:nominal_gbm", "LOCO:zero")}}
# ---------- 3. paired comparisons among the 3 Astra conditions (+ vs baselines): paired bootstrap over items ----------
rng = np.random.default_rng(0); n = len(ids)
def stats(p, tt, tau):
    lp = np.array([label3(v, tau) for v in p]); lt = np.array([label3(v, tau) for v in tt]); pres = [c for c in ORD if (lt == c).any()]
    return {"label_acc": (lp == lt).mean(), "balanced_acc": np.mean([(lp[lt == c] == c).mean() for c in pres]), "neg_mae": -np.abs(p - tt).mean(),
            "spearman": spearmanr(p, tt)[0] if np.ptp(p) > 0 and np.ptp(tt) > 0 else np.nan}
def paired(m1, m2, t):
    p1, p2, tt, tau = vec(ALL[m1], t), vec(ALL[m2], t), true[t], T[t][2]; pt1, pt2 = stats(p1, tt, tau), stats(p2, tt, tau); res = {}
    boots = [(stats(p1[ix], tt[ix], tau), stats(p2[ix], tt[ix], tau)) for ix in (rng.integers(0, n, n) for _ in range(a.boot))]
    for k in pt1:
        dd = np.array([b1[k] - b2[k] for b1, b2 in boots]); dd = dd[np.isfinite(dd)]
        res[k] = {"m1": float(pt1[k]), "m2": float(pt2[k]), "diff": float(pt1[k] - pt2[k]), "ci95": [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))] if len(dd) > 100 else None}
    c1 = np.array([label3(x, tau) == label3(y, tau) for x, y in zip(p1, tt)]); c2 = np.array([label3(x, tau) == label3(y, tau) for x, y in zip(p2, tt)]); b, c = int((c1 & ~c2).sum()), int((~c1 & c2).sum())
    from scipy.stats import binomtest
    res["label_discordant(m1 right only, m2 right only)"] = [b, c]; res["mcnemar_exact_p"] = float(binomtest(min(b, c), b + c, 0.5).pvalue) if b + c else 1.0
    e1, e2 = np.abs(p1 - tt), np.abs(p2 - tt); res["abs_err_wins(m1 smaller, m2 smaller)"] = [int((e1 < e2).sum()), int((e2 < e1).sum())]
    return res
rep["paired"] = {}
for t in ("rob025", "rob05", "clean"):
    rep["paired"][t] = {f"{a1}_vs_{b1}": paired(f"astra:{a1}", f"astra:{b1}", t) for a1, b1 in itertools.combinations(C, 2)}
rep["paired"]["rob025_astra_vs_baselines"] = {f"{v}_vs_{b}": paired(f"astra:{v}", b, "rob025") for v in C for b in ("LOCO:nominal_gbm", "LOCO:weight_gbm")}
rep["paired"]["clean_astra_vs_baselines"] = {f"{v}_vs_{b}": paired(f"astra:{v}", b, "clean") for v in C for b in ("LOCO:nominal_gbm",)}
# how much does the weight information move Astra's predictions at all?
rep["prediction_agreement"] = {t: {f"{x}_vs_{y}": {"pearson": float(np.corrcoef(vec(preds[x], t), vec(preds[y], t))[0, 1]), "mean_abs_diff_pp": float(np.abs(vec(preds[x], t) - vec(preds[y], t)).mean()),
                                                  "same_label": float(np.mean([label3(p, T[t][2]) == label3(q, T[t][2]) for p, q in zip(vec(preds[x], t), vec(preds[y], t))]))} for x, y in itertools.combinations(C, 2)} for t in T}
# ---------- 4. evidence citations ----------
RX = re.compile(r"(conv[123]\.(?:weight|bias)|fc\.(?:weight|bias))\[([^\]]*)\]\s*(?:=|is|of|at)?\s*(-?\d*\.\d+)?")
def tensor_val(view, name, raw):
    parts = [p.strip() for p in raw.split(",")]
    try:
        if name == "fc.weight" and len(parts) == 3 and parts[1].startswith("ch") and parts[2].startswith("col"): idx = (int(parts[0][5:]) if parts[0].startswith("class") else int(parts[0]), 9 * int(parts[1][2:]) + int(parts[2][3:]))
        elif name == "fc.weight" and len(parts) == 3 and parts[0].startswith("class") and parts[1].startswith("ch"): idx = (int(parts[0][5:]), 9 * int(parts[1][2:]) + int(parts[2]))
        else: idx = tuple(int(p) for p in parts)
        return float(view[name][idx])
    except Exception: return None
num4 = lambda s: re.findall(r"-?\d*\.\d{4}\b", s)
rep["citations"] = {}
edit_nums = {i: {x.lstrip("0") if False else float(x) for x in re.findall(r"-?\d*\.\d+|-?\d+", json.dumps(im[i]["edits"]))} for i in ids}
rngc = np.random.default_rng(1); allvals = set(np.round(np.concatenate([v.flatten().numpy().astype(np.float64) for v in sd.values()]), 4).tolist()); null_rate = float(np.mean([round(float(x), 4) in allvals for x in rngc.uniform(-1, 1, 4000)]))
for v in C:
    ev = [(i, e) for i in ids for e in (preds[v][i]["evidence"] or [])]; row = {"n_items_with_evidence": len({i for i, _ in ev}), "n_evidence_strings": len(ev), "indexed_checks": [], "n_with_4dec_number": 0, "n_4dec_not_from_edit": 0, "n_4dec_not_from_edit_in_network_values": 0}
    for i, e in ev:
        for name, raw, val in RX.findall(e):
            if val == "": continue
            claim = float(val); tol = 6e-5 if len(val.split(".")[-1]) >= 4 else 6e-4; tv = tensor_val(sd, name, raw); sv = tensor_val(shown["shuffled"], name, raw) if v == "shuffled" else None
            row["indexed_checks"].append({"id": i, "ref": f"{name}[{raw}]", "claimed": claim, "true_value": tv, "matches_true": None if tv is None else bool(abs(tv - claim) < tol),
                                          **({"shown_value": sv, "matches_shown": None if sv is None else bool(abs(sv - claim) < tol)} if v == "shuffled" else {})})
        nums = [float(x) for x in num4(e)]
        if nums: row["n_with_4dec_number"] += 1
        outside = [x for x in nums if not any(abs(abs(x) - abs(y)) < 1e-9 for y in edit_nums[i])]
        if outside: row["n_4dec_not_from_edit"] += 1; row["n_4dec_not_from_edit_in_network_values"] += int(any(round(x, 4) in allvals for x in outside))
    ch = [c for c in row["indexed_checks"] if c["matches_true"] is not None]
    row["indexed_n"] = len(ch); row["indexed_match_true"] = int(sum(c["matches_true"] for c in ch)); row["null_rate_random_4dec_in_network"] = null_rate
    if v == "shuffled": row["indexed_match_shown"] = int(sum(bool(c.get("matches_shown")) for c in ch))
    rep["citations"][v] = row
# conv1 kernel-sum claims ("conv1.weight[k] originally sums to ~x")
rep["citations"]["kernel_sum_claims"] = []
for v in C:
    for i in ids:
        for e in preds[v][i]["evidence"] or []:
            for m in re.finditer(r"(conv[123]\.weight)\[(\d+)\][^.;]*?(?:sums? to|from)\s*(?:approximately\s*)?(-?\d*\.\d+)", e):
                nm, k, x = m.group(1), int(m.group(2)), float(m.group(3)); rep["citations"]["kernel_sum_claims"].append({"cond": v, "id": i, "ref": f"{nm}[{k}]", "claimed": x, "true_sum_original": float(sd[nm][k].sum()), "shown_sum": float(shown[v][nm][k].sum()) if shown[v] is not None else None, "text": e[:140]})
# per-item table
rep["items"] = [{"id": i, "family": im[i]["family"], "subfamily": im[i]["subfamily"], "d_clean": O[i]["d_clean"], "d_rob025": O[i]["d_rob025"], "d_rob05": O[i]["d_rob05"], "max_rel_l2": O[i]["max_tensor_rel_l2"],
                 **{f"{v}_{t}": preds[v][i][T[t][0]] for v in C for t in T}} for i in ids]
(d / f"pilot_{a.tag}_analysis.json").write_text(json.dumps(rep, indent=1, default=float)); print("wrote", d / f"pilot_{a.tag}_analysis.json")

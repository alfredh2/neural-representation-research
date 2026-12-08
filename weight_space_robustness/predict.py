"""Track A: Astra PREDICTS the effect of predefined weight edits (no tools, no data, no measurements, no feedback). One call per batch of interventions, no retries.
Conditions: real (true weights) | shuffled (values permuted within each tensor) | noweights (architecture + tensor shapes only). The text is identical except for the parameter block.
The runner never reads measured outcomes: they live in a separate private file that only the scorer opens."""
import json, math, re
import numpy as np
from scipy.stats import spearmanr, pearsonr
from sklearn.metrics import roc_auc_score, f1_score
from .config import ROOT
from .inweights import serialize_weights, serialize_headers, OPS_DOC
from .interventions import TAU_CLEAN, TAU_ROB, label3
from . import access

SYSTEM = ("You are an expert in neural-network analysis. You will be given a small trained image classifier (its architecture and, depending on the task version, its parameters) and a list of "
          "proposed direct edits to its parameters. For each edit you predict its measured effect. You have no tools, no code execution, no data and no measurements: you reason in text and give one final answer.")

def _arch(n):
    return f"""ARCHITECTURE (all convolutions are 3x3 with padding 1; no batch-norm, no dropout)
 input x in [0,1], shape [B,1,28,28]
 -> z = (x - 0.2860) / 0.3530                      (fixed normalisation inside the model)
 -> conv1: 1->16 channels, ReLU, 2x2 max-pool       (28x28 -> 14x14)
 -> conv2: 16->32 channels, ReLU, 2x2 max-pool      (14x14 -> 7x7)
 -> conv3: 32->32 channels, ReLU                    (7x7)
 -> adaptive average pool to 3x3, flatten channel-major (feature = channel*9 + row*3 + col)   (288 features)
 -> fc: 288 -> 10 logits; prediction = argmax. Classes: 0 t-shirt, 1 trouser, 2 pullover, 3 dress, 4 coat, 5 sandal, 6 shirt, 7 sneaker, 8 bag, 9 ankle boot.
 Conv weights have shape [out_channels, in_channels, 3, 3]. Total learnable parameters: {n}."""

TASK = f"""TASK
Below is a fully specified trained convolutional network for 10-class Fashion-MNIST classification (grayscale 28x28 images, pixel values in [0,1]), followed by a list of proposed parameter edits.
Each edit is applied separately to the ORIGINAL network (edits are never combined). For each edit, the edited network is later measured on a large set of held-out images against the original network:
  - clean accuracy (ordinary accuracy, no perturbation),
  - robust accuracy under a white-box L-infinity PGD attack (20 steps, 2 random restarts, cross-entropy loss) at eps = 0.025 and at eps = 0.05 on the [0,1] pixel scale.
YOUR JOB: for every edit, predict the CHANGE (edited minus original) in each of these three accuracies, in percentage points (e.g. -1.3 means 1.3 points lower; 0 means no change).
Context: the edits were designed as a mixture of families and sizes; many are near-neutral, some help and some hurt, and a prediction of "no change" is correct only when the true change is small:
a change counts as "approximately unchanged" if |clean change| < {TAU_CLEAN} points or |robust change| < {TAU_ROB} point. Predict magnitudes as well as directions.
You cannot run the network, you cannot see any data or measurements, and you will receive no feedback: this is a single-shot prediction."""

FORMAT = """ANSWER FORMAT
First reason in plain text, briefly. Then finish with ONE fenced json block, and nothing after it:
```json
{"predictions": [
  {"id": "<edit id>", "clean_delta_pp": <number>, "robust025_delta_pp": <number>, "robust05_delta_pp": <number>,
   "confidence_clean": <0..1: probability your clean-accuracy direction (up / approximately unchanged / down) is right>,
   "confidence_robust": <0..1: same for robust accuracy at eps=0.025>,
   "evidence": ["<numerical weight properties (parameter names/indices and values, norms, patterns), if any, that informed THIS prediction; [] if it rests on architecture-level or generic reasoning only>"]}
]}
```
The list must contain exactly one entry for each edit id, in any order. Numbers must be literal."""

def fmt_edit(it): return json.dumps(it["edits"], separators=(",", ":"))

def build_predict_prompt(view, items, variant="real"):
    """`view` = the state dict the model may see (true weights for 'real', permuted for 'shuffled', ignored for 'noweights'). Items contribute ONLY id + edit list (no family, strength, target or outcome)."""
    wtxt, n = serialize_headers(view) if variant == "noweights" else serialize_weights(view)
    head = f"""{TASK}

{_arch(n)}

{OPS_DOC}

"""
    param = (f"PARAMETERS (every learnable parameter exactly once, rounded to 4 decimals; the leading zero is omitted: '.4267' means 0.4267, '-.0781' means -0.0781, '1.0599' is 1.0599)\n\n{wtxt}\nEND OF PARAMETERS.\n"
             if variant != "noweights" else
             f"PARAMETERS: the numerical values of this network's parameters are NOT provided in this version of the task. Only the tensor names and shapes are given:\n\n{wtxt}\n\nEND OF PARAMETER LIST.\n")
    edits = "EDITS TO PREDICT (each applied separately to the original network)\n" + "\n".join(f"id {it['id']}: {fmt_edit(it)}" for it in items) + "\n"
    user = head + param + "\n" + edits + "\n" + FORMAT
    if variant == "noweights":
        user = user.replace("Below is a fully specified trained convolutional network", "Below is the architecture of a trained convolutional network").replace("you cannot see any data or measurements", "you cannot see its weights, any data or any measurements")
    return SYSTEM, user, n

def _extract(text):
    if not text or not text.strip(): raise ValueError("empty response")
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    if not blocks: raise ValueError("no fenced JSON block")
    try: obj = json.loads(blocks[-1])
    except json.JSONDecodeError as e: raise ValueError(f"JSON does not parse: {e}")
    if not isinstance(obj, dict) or not isinstance(obj.get("predictions"), list): raise ValueError("JSON must contain a 'predictions' list")
    return obj

def parse_predictions(text, ids):
    """Strict. -> (preds {id: dict}, issues [..]). Missing/duplicate/invalid entries are recorded and EXCLUDED (never repaired, never re-asked)."""
    obj = _extract(text); ids = set(ids); preds, issues, seen = {}, [], set()
    for e in obj["predictions"]:
        i = e.get("id") if isinstance(e, dict) else None
        if i not in ids: issues.append(f"unknown id {i!r}"); continue
        if i in seen: issues.append(f"duplicate id {i}"); preds.pop(i, None); continue
        seen.add(i); ok = True
        for k in ("clean_delta_pp", "robust025_delta_pp", "robust05_delta_pp"):
            v = e.get(k); ok &= isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and abs(v) <= 100
        for k in ("confidence_clean", "confidence_robust"):
            v = e.get(k); ok &= isinstance(v, (int, float)) and not isinstance(v, bool) and 0 <= v <= 1
        if not ok: issues.append(f"invalid fields for {i}"); continue
        preds[i] = {k: (float(e[k]) if k != "evidence" else e.get(k)) for k in ("clean_delta_pp", "robust025_delta_pp", "robust05_delta_pp", "confidence_clean", "confidence_robust")}
        preds[i]["evidence"] = e.get("evidence") if isinstance(e.get("evidence"), list) else None
    issues += [f"missing id {i}" for i in sorted(ids - seen)]
    return preds, issues

# ---- runner (mock by default; the REAL path needs allow_real_api and is wired to the same Budget/Ledger as every other experiment) ------------
def run_predictions(items, view, variant, cfg, backend_kind="mock", mock_fn=None, batch_size=20, out_dir="results/track_a/runs", tag="p0", allow_real_api=False, ledger_path=None, force=False,
                    budget=None, combined_cap_usd=None):
    """`budget` (optional): a Budget SHARED across several run_predictions calls (one fresh, un-chained backend per call). `combined_cap_usd`: hard cap on the shared budget's spend; a call is refused
    BEFORE being sent unless spent-so-far + this call's worst case (1.15 x estimated input at the uncached price + max_output_tokens at the output price) <= cap."""
    from .llm_client import Budget, Ledger, OpenAIBackend, LLMResponse, BackendError, BudgetExceeded
    from .inweights_run import count_tokens, worst_case
    out = ROOT / out_dir; out.mkdir(parents=True, exist_ok=True); name = f"predict_{variant}_{tag}"
    if (out / f"{name}.json").exists() and not force: raise FileExistsError(f"{name}.json exists")
    batches = [items[i:i + batch_size] for i in range(0, len(items), batch_size)]; real = backend_kind == "openai"
    prompts = [build_predict_prompt(view, b, variant) for b in batches]; est = [count_tokens(s + "\n" + u)[0] for s, u, _ in prompts]
    wc = [worst_case(cfg, t) for t in est]; total_wc = sum(wc)
    cap = combined_cap_usd if combined_cap_usd is not None else cfg["budget"]["max_session_usd"]; already = budget.spent if budget is not None else 0.0
    if real and already + total_wc > cap: raise BudgetExceeded(f"worst-case ${total_wc:.2f} for {len(batches)} calls + ${already:.2f} already spent exceeds cap ${cap}; refusing before any call")
    budget = budget or Budget(cfg, Ledger(ledger_path or ROOT / "results/api_ledger.json", cfg["budget"]["global_cap_usd"]) if real else None)
    backend = OpenAIBackend(cfg, budget, allow_real_api) if real else None
    res = {"name": name, "variant": variant, "tag": tag, "n_items": len(items), "n_batches": len(batches), "batch_size": batch_size, "est_input_tokens": est, "worst_case_usd_total": round(total_wc, 3),
           "is_mock": not real, "values_in_prompt": variant != "noweights", "tools_offered": [], "model": cfg["llm"]["model"] if real else "mock", "reasoning_effort": cfg["llm"]["reasoning_effort"], "batches": [], "preds": {}, "issues": [], "cap_usd": cap, "spent_before_usd": already}
    for bi, (b, (s, u, _)) in enumerate(zip(batches, prompts)):
        (out / f"{name}.b{bi}.prompt.txt").write_text("### SYSTEM\n" + s + "\n\n### USER\n" + u)
        try:
            if real: r = backend.send(s, [{"role": "user", "content": u}], [])           # ONE call per batch; no retry
            else: r = LLMResponse([], text=mock_fn(variant, b), usage={"input": 0, "cached": 0, "output": 0, "reasoning": 0}, cost=0.0, response_id="mock", status="completed")
        except (BudgetExceeded, BackendError) as e: res["batches"].append({"batch": bi, "status": "api_failure", "failure": str(e)[:300]}); res["issues"].append(f"batch {bi}: api_failure"); break
        (out / f"{name}.b{bi}.response.txt").write_text(r.text or "")
        try: p, iss = parse_predictions(r.text, [it["id"] for it in b]); res["preds"].update(p); res["issues"] += [f"batch {bi}: {x}" for x in iss]; st = "parsed"
        except ValueError as e: st = "unparseable"; res["issues"].append(f"batch {bi}: {e}")
        res["batches"].append({"batch": bi, "status": st, "prompt_sha": access.sha(s + u), "usage": r.usage, "incomplete_reason": r.incomplete_reason, "cost_usd": r.cost, "response_status": r.status, "ids": [it["id"] for it in b]})
    res["total_cost_usd"] = round(sum(b.get("cost_usd") or 0 for b in res["batches"]), 5); (out / f"{name}.json").write_text(json.dumps(res, default=float)); return res

# ---- scoring ----------------------------------------------------------------------------------------------------------------------------------
TARGETS = {"clean": ("clean_delta_pp", "d_clean", TAU_CLEAN, "confidence_clean"), "rob025": ("robust025_delta_pp", "d_rob025", TAU_ROB, "confidence_robust"), "rob05": ("robust05_delta_pp", "d_rob05", TAU_ROB, None)}
def _ece(conf, ok, bins=5):
    conf, ok = np.array(conf), np.array(ok, float); e = 0.0
    for lo in np.linspace(0, 1, bins + 1)[:-1]:
        m = (conf >= lo) & (conf < lo + 1 / bins + (1e-9 if lo + 1 / bins >= 1 else 0))
        if m.any(): e += m.mean() * abs(conf[m].mean() - ok[m].mean())
    return float(e)

def score_arrays(pred, true, tau, conf=None):
    pred, true = np.asarray(pred, float), np.asarray(true, float); n = len(true); lp = np.array([label3(v, tau) for v in pred]); lt = np.array([label3(v, tau) for v in true]); out = {"n": n}
    out["label_acc"] = float((lp == lt).mean()); present = [c for c in ("up", "same", "down") if (lt == c).any()]
    out["balanced_acc"] = float(np.mean([(lp[lt == c] == c).mean() for c in present])); out["macro_f1"] = float(f1_score(lt, lp, labels=present, average="macro", zero_division=0))
    out["label_dist_true"] = {c: int((lt == c).sum()) for c in ("up", "same", "down")}; out["label_dist_pred"] = {c: int((lp == c).sum()) for c in ("up", "same", "down")}
    out["mae"] = float(np.abs(pred - true).mean()); out["mae_zero_predictor"] = float(np.abs(true).mean()); out["mae_skill_vs_zero"] = float(1 - out["mae"] / out["mae_zero_predictor"]) if out["mae_zero_predictor"] > 0 else None
    out["spearman"] = float(spearmanr(pred, true)[0]) if n > 2 and np.ptp(pred) > 0 and np.ptp(true) > 0 else None; out["pearson"] = float(pearsonr(pred, true)[0]) if n > 2 and np.ptp(pred) > 0 and np.ptp(true) > 0 else None
    nz = lt != "same"; out["n_nonneutral"] = int(nz.sum()); out["sign_acc_nonneutral"] = float(((np.sign(pred[nz]) == np.sign(true[nz])) & (np.abs(pred[nz]) >= tau)).mean()) if nz.any() else None   # must call a direction beyond tau
    if conf is not None:
        conf = np.asarray(conf, float); ok = lp == lt; out["brier"] = float(((conf - ok) ** 2).mean()); out["ece"] = _ece(conf, ok); out["mean_conf"] = float(conf.mean()); out["acc"] = float(ok.mean())
        out["auroc_conf_vs_correct"] = float(roc_auc_score(ok, conf)) if 0 < ok.sum() < n else None
    return out

def score(preds, items, outcomes, gross_l2=0.25):
    """preds {id: pred dict}; outcomes list from interventions.ground_truth (+labels). Scores every target on all / mild (max tensor rel-L2 < gross_l2) subsets and per family. Items with missing predictions are counted as `missing`."""
    om = {o["id"]: o for o in outcomes if not o.get("rejected")}; im = {it["id"]: it for it in items}; ids = [i for i in om if i in preds]; res = {"n_items": len(om), "n_scored": len(ids), "missing": len(om) - len(ids), "targets": {}}
    mild = [i for i in ids if om[i]["max_tensor_rel_l2"] < gross_l2]
    for t, (pk, tk, tau, ck) in TARGETS.items():
        r = {}
        for nm, sel in (("all", ids), ("mild", mild)):
            if len(sel) < 3: continue
            r[nm] = score_arrays([preds[i][pk] for i in sel], [om[i][tk] for i in sel], tau, [preds[i][ck] for i in sel] if ck else None)
        r["by_family"] = {}
        for f in sorted({im[i]["family"] for i in ids}):
            sel = [i for i in ids if im[i]["family"] == f]
            if len(sel) >= 3: r["by_family"][f] = {k: v for k, v in score_arrays([preds[i][pk] for i in sel], [om[i][tk] for i in sel], tau).items() if k in ("n", "label_acc", "mae", "mae_zero_predictor", "spearman")}
        res["targets"][t] = r
    return res

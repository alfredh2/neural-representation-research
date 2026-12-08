"""Track A baselines that predict measured effects WITHOUT any LLM.
  zero            predicts 'no change' everywhere
  mean            predicts the training-set mean effect
  nominal_gbm     gradient-boosted trees on features readable from the EDIT TEXT + architecture only (family, layer, nominal strength, #edited values, #params changed). No weights.
  weight_gbm      nominal features + weight-derived features (relative edit size vs tensor norms, norms/gains/biases of the targeted channel or row, high-frequency energy of targeted kernels).
Fitted on OTHER checkpoints' outcomes (leave-one-checkpoint-out) or on OTHER families (leave-one-family-out), so they use outcome information an LLM never receives: they are strong reference points."""
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from .interventions import FAMILIES, nb_matrix

SUBS = ["smooth", "sharpen", "scale", "col_scale", "row_scale", "bias_shift", "global_scale", "fc_fitted", "fc_random", "conv1_random", "filter_noise", "row_noise", "spike", "fp_rescale", "tiny_noise", "scale_1pct", "bias_nudge"]
LAYERS = ["conv1", "conv2", "conv3", "fc"]

def _nvals(it):
    n = 0
    for e in it["edits"]:
        for k in ("values", "u", "v", "matrix"):
            if k in e: n += np.size(np.array(e[k]))
    return n

def nominal_features(it):
    t = it["target"]; f = [float(it["family"] == x) for x in FAMILIES] + [float(it["subfamily"] == x) for x in SUBS] + [float(t.get("layer") == x) for x in LAYERS]
    f += [it["strength"], abs(it["strength"]), len(it["edits"]), np.log1p(_nvals(it)), float(isinstance(t.get("filters"), list)), float(len(t["filters"]) if isinstance(t.get("filters"), list) else 0)]
    return f

def weight_features(it, sd, out):
    """`out` = ground-truth record of this item (only its EDIT-size fields n_changed / rel_l2 / max_abs are used; these depend on the weights and the edit, never on measured accuracy)."""
    t = it["target"]; L = t.get("layer"); f = [out["max_tensor_rel_l2"], out["global_rel_l2"], out["max_abs"], np.log1p(out["n_changed"])]
    def med(x): return float(x.median()) + 1e-9
    a = b = bias = hf = 0.0; ra = rb = 0.0
    if L in ("conv1", "conv2", "conv3"):
        W = sd[f"{L}.weight"].cpu().double(); nxt = {"conv1": "conv2.weight", "conv2": "conv3.weight"}.get(L)
        inn = W.flatten(1).norm(dim=1); outn = (sd[nxt].cpu().double().transpose(0, 1).flatten(1).norm(dim=1) if nxt else sd["fc.weight"].cpu().double().reshape(10, W.shape[0], 9).transpose(0, 1).flatten(1).norm(dim=1))
        c = t.get("channel"); flt = t.get("filters")
        sel = [c] if c is not None else (list(range(W.shape[0])) if flt in (None, "all") else flt)
        a = inn[sel].mean().item(); b = outn[sel].mean().item(); bias = sd[f"{L}.bias"].cpu().double()[sel].mean().item(); ra, rb = a / med(inn), b / med(outn)
        A = nb_matrix().double(); K = W[sel].reshape(-1, 9); hf = ((K - K @ A.T).norm() / (K.norm() + 1e-9)).item()
    elif L == "fc":
        W = sd["fc.weight"].cpu().double(); c = t.get("channel"); k = t.get("class")
        if c is not None: col = W[:, 9 * c:9 * c + 9].norm().item(); allc = W.reshape(10, 32, 9).transpose(0, 1).flatten(1).norm(dim=1); a = col; ra = col / med(allc)
        elif k is not None: rown = W.norm(dim=1); a = rown[k].item(); ra = a / med(rown); bias = sd["fc.bias"].cpu().double()[k].item()
        else: a = W.norm().item()
    return f + [a, b, bias, hf, ra, rb]

def design_matrix(items, outs, sds, kind):
    X = []
    for it, o, sd in zip(items, outs, sds):
        x = nominal_features(it)
        if kind == "weight": x = x + weight_features(it, sd, o)
        X.append(x)
    return np.array(X, float)

def fit_predict(Xtr, Ytr, Xte, seed=0):
    P = {}
    for t, y in Ytr.items():
        m = GradientBoostingRegressor(n_estimators=150, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=seed).fit(Xtr, y); P[t] = m.predict(Xte)
    return P

TKEY = {"clean": "d_clean", "rob025": "d_rob025", "rob05": "d_rob05"}
def to_preds(ids, P, conf=0.5):
    return {i: {"clean_delta_pp": float(P["clean"][k]), "robust025_delta_pp": float(P["rob025"][k]), "robust05_delta_pp": float(P["rob05"][k]), "confidence_clean": conf, "confidence_robust": conf, "evidence": None} for k, i in enumerate(ids)}

def run_baselines(sets, holdout, mode="checkpoint", seed=0):
    """sets: list of dicts {name, ckpt, role ('final'|'explore'), items, outs (valid ground-truth records, aligned), sd}.
    mode 'checkpoint': test = FINAL pool of checkpoint `holdout`; train = every set of the OTHER checkpoints (both roles).
    mode 'family': test = FINAL pool items of family `holdout` (all checkpoints); train = every set, excluding that family.
    -> (ids, {baseline: preds}) for the test items."""
    def collect(S, keep):
        k = [j for j, it in enumerate(S["items"]) if keep(it)]; return [S["items"][j] for j in k], [S["outs"][j] for j in k], [S["sd"]] * len(k)
    tr, te = [], []
    for S in sets:
        if mode == "checkpoint":
            if S["ckpt"] != holdout: tr.append(collect(S, lambda it: True))
            elif S["role"] == "final": te.append(collect(S, lambda it: True))
        else:
            tr.append(collect(S, lambda it: it["family"] != holdout))
            if S["role"] == "final": te.append(collect(S, lambda it: it["family"] == holdout))
    cat = lambda parts, j: [x for p in parts for x in p[j]]
    its_tr, o_tr, sd_tr, its_te, o_te, sd_te = cat(tr, 0), cat(tr, 1), cat(tr, 2), cat(te, 0), cat(te, 1), cat(te, 2)
    ids = [it["id"] for it in its_te]; Y = {t: np.array([o[k] for o in o_tr]) for t, k in TKEY.items()}; res = {}
    res["zero"] = to_preds(ids, {t: np.zeros(len(ids)) for t in TKEY}); res["mean"] = to_preds(ids, {t: np.full(len(ids), Y[t].mean()) for t in TKEY})
    for kind, nm in (("nominal", "nominal_gbm"), ("weight", "weight_gbm")):
        res[nm] = to_preds(ids, fit_predict(design_matrix(its_tr, o_tr, sd_tr, kind), Y, design_matrix(its_te, o_te, sd_te, kind), seed))
    return ids, res

"""Interpretation vs intervention. Astra's predicted 'vulnerable' channels are recorded first, then tested by local ablation
(zeroing a channel's filter + bias) against matched random channel sets. Gradient-based (Taylor) sensitivity rankings are computed
locally for comparison and are NEVER shown to the LLM. Ablation effects are association-level evidence only: a change in robust
accuracy after ablation does not by itself show that vulnerability is localised in that channel."""
import copy, random, torch, torch.nn.functional as F
from .evaluate import clean_acc, robust_correct
from .attacks import pgd_linf

def ablate(model, comps):
    m = copy.deepcopy(model)
    with torch.no_grad():
        for c in comps:
            L = getattr(m, c["layer"]); L.weight[c["channel"]] = 0; L.bias[c["channel"]] = 0
    return m.eval()

def taylor_ranking(model, dev, a, eps=0.05):
    """Channel importance = mean |sum_hw act * dLoss/dact| on adversarial dev inputs (local gradient ranking; hidden from the LLM)."""
    xa, _ = pgd_linf(model, dev.x, dev.y, eps, 20, 1, "ce", a["rel_step"], a["seed"])
    xa.requires_grad_(False)
    logits, acts = model(xa, True)
    for t in acts.values(): t.retain_grad()
    F.cross_entropy(logits, dev.y).backward()
    sc = []
    for l, t in acts.items():
        imp = (t * t.grad).sum((2, 3)).abs().mean(0)
        sc += [(imp[c].item(), l, c) for c in range(imp.numel())]
    return [{"layer": l, "channel": c, "score": s} for s, l, c in sorted(sc, reverse=True)]

def _effect(model, comps, val, cfg, base):
    a = cfg["attack"] if "attack" in cfg else cfg; s = a["selection"]; m = ablate(model, comps)
    cl = clean_acc(m, val.x, val.y); rb = robust_correct(m, val.x, val.y, s["eps"], s["tier"], a).float().mean().item()
    return {"d_clean": cl - base["clean"], "d_robust": rb - base["robust"], "d_gap": (cl - rb) - (base["clean"] - base["robust"])}

def evaluate_predictions(model, preds, splits, cfg, seed, n_random=30):
    a = cfg["attack"] if "attack" in cfg else cfg; s = a["selection"]; val = splits.val
    base = {"clean": clean_acc(model, val.x, val.y), "robust": robust_correct(model, val.x, val.y, s["eps"], s["tier"], a).float().mean().item()}
    sizes = {"conv1": model.conv1.out_channels, "conv2": model.conv2.out_channels, "conv3": model.conv3.out_channels}
    pred = _effect(model, preds, val, cfg, base); rng = random.Random(seed)
    layers = [p["layer"] for p in preds]; rand = []
    for _ in range(n_random):    # random control: same number of channels PER LAYER
        picks = []
        for l in sorted(set(layers)):
            picks += [{"layer": l, "channel": c} for c in rng.sample(range(sizes[l]), layers.count(l))]
        rand.append(_effect(model, picks, val, cfg, base))
    rk = taylor_ranking(model, splits.dev, a); k = len(preds); gtop = [{"layer": r["layer"], "channel": r["channel"]} for r in rk[:k]]
    P = {(p["layer"], p["channel"]) for p in preds}; G = {(p["layer"], p["channel"]) for p in gtop}
    pct = lambda key, v: sum(r[key] <= v for r in rand) / len(rand)
    return {"baseline_val": base, "predicted": pred, "random_mean": {k_: sum(r[k_] for r in rand) / len(rand) for k_ in pred},
            "random_all": rand, "percentile_of_predicted_among_random": {k_: pct(k_, pred[k_]) for k_ in pred},
            "gradient_top_k_ablation": _effect(model, gtop, val, cfg, base), "jaccard_pred_vs_gradient_top_k": len(P & G) / max(len(P | G), 1),
            "caveat": "ablation effects are associative; compare against random draws, do not read as proof of localised vulnerability"}

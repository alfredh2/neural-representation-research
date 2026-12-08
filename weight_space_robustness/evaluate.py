"""Independent robustness evaluator: clean acc, robust acc sweeps (fresh attacks per model), min-eps estimates,
gradient-masking diagnostics, optional AutoAttack."""
import torch
from .attacks import pgd_linf, fgsm, min_eps_search

def _batches(n, bs):
    for i in range(0, n, bs): yield slice(i, min(i + bs, n))

@torch.no_grad()
def clean_correct(model, x, y, bs=4096):
    model.eval()
    return torch.cat([model(x[s]).argmax(1) == y[s] for s in _batches(len(y), bs)])

def clean_acc(model, x, y): return clean_correct(model, x, y).float().mean().item()

def tier_cfg(acfg, tier): return acfg["tiers"][tier]

def robust_correct(model, x, y, eps, tier, acfg, bs=2500):
    """Boolean mask: correct under the WORST CASE over the tier's losses, with restarts. Fresh attack on `model`."""
    if eps == 0: return clean_correct(model, x, y)
    t = tier_cfg(acfg, tier); out = []
    for s in _batches(len(y), bs):
        xb, yb = x[s], y[s]; ok = clean_correct(model, xb, yb)
        for li, loss in enumerate(t["losses"]):      # later losses only attack samples still correct
            idx = ok.nonzero().flatten()
            if len(idx) == 0: break
            _, fooled = pgd_linf(model, xb[idx], yb[idx], eps, t["steps"], t["restarts"], loss, acfg["rel_step"], acfg["seed"] + 101 * li)
            ok[idx[fooled]] = False
        out.append(ok)
    return torch.cat(out)

def robust_acc_sweep(model, x, y, eps_list, tier, acfg):
    return {float(e): robust_correct(model, x, y, e, tier, acfg).float().mean().item() for e in eps_list}

def evaluate_suite(model, x, y, acfg, tier="standard", eps_list=None):
    eps_list = eps_list or tier_cfg(acfg, tier).get("eps") or acfg["eps_sweep"]
    return {"tier": tier, "n": len(y), "clean": clean_acc(model, x, y), "robust": robust_acc_sweep(model, x, y, eps_list, tier, acfg)}

def min_eps_summary(model, x, y, acfg, n=None):
    m = acfg["min_eps"]; n = n or m["n"]
    e, cens = min_eps_search(model, x[:n], y[:n], m["eps_max"], m["iters"], m["steps"], m["restarts"], acfg["rel_step"], acfg["seed"])
    q = torch.quantile(e, torch.tensor([.1, .25, .5, .75, .9], device=e.device)).tolist()
    return {"n": int(len(e)), "mean": e.mean().item(), "median": q[2], "quantiles_10_25_50_75_90": q,
            "frac_censored_at_eps_max": cens.float().mean().item(), "eps_max": m["eps_max"],
            "note": "attack-based upper-bound estimate; NOT a certified minimum", "values": [round(v, 5) for v in e.tolist()]}

def masking_checks(model, x, y, acfg, eps_ref=0.10, std_sweep=None, strong_at_ref=None):
    """Heuristics for gradient masking / weak-attack artefacts. Flags are warnings, not proofs."""
    tol = acfg["masking"]["tolerance"]
    xf = torch.cat([fgsm(model, x[s], y[s], eps_ref) for s in _batches(len(y), 2500)])
    with torch.no_grad():
        fg = (model(xf).argmax(1) == y).float().mean().item()
    sweep = std_sweep or robust_acc_sweep(model, x, y, acfg["eps_sweep"], "standard", acfg)
    std = sweep[float(eps_ref)] if float(eps_ref) in sweep else robust_correct(model, x, y, eps_ref, "standard", acfg).float().mean().item()
    strong = strong_at_ref if strong_at_ref is not None else robust_correct(model, x, y, eps_ref, "strong", acfg).float().mean().item()
    accs = [sweep[float(e)] for e in acfg["eps_sweep"]]
    flags = []
    if std - strong > tol: flags.append(f"strong attack lowers robust acc by {std-strong:.3f} (> {tol}): standard PGD may be weak")
    if fg < std - 1e-9: flags.append(f"FGSM ({fg:.3f}) stronger than PGD ({std:.3f}): suggests gradient masking / weak PGD")
    if any(b > a + 0.005 for a, b in zip(accs, accs[1:])): flags.append("robust accuracy not monotone in eps")
    if accs[-1] > 0.10 and accs[-1] > 0.5 * accs[0]: flags.append("robust acc stays high at largest eps (unusual for undefended net)")
    return {"eps_ref": eps_ref, "fgsm": fg, "pgd_standard": std, "pgd_strong": strong, "standard_sweep": sweep, "flags": flags}

def autoattack_acc(model, x, y, eps, n=1000):
    """Optional: AutoAttack via the `autoattack` or `torchattacks` package if installed; else None (reported as skipped)."""
    try:
        from autoattack import AutoAttack
        adv = AutoAttack(model, norm="Linf", eps=eps, version="standard", verbose=False).run_standard_evaluation(x[:n], y[:n], bs=500)
    except ImportError:
        try:
            import torchattacks
            adv = torchattacks.AutoAttack(model, norm="Linf", eps=eps, version="standard", n_classes=10, seed=0)(x[:n], y[:n])
        except ImportError:
            return None
    with torch.no_grad():
        return (model(adv).argmax(1) == y[:n]).float().mean().item()

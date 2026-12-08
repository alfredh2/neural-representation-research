"""Controls. Random / heuristic edits are matched to a reference edit (per-tensor count and L2). Adversarial fine-tuning and
black-box search use gradients / feedback respectively and are reported as separate, labelled reference methods."""
import copy, math, torch, torch.nn.functional as F
from .patching import edit_stats
from .attacks import pgd_linf
from .config import seed_everything
from .evaluate import evaluate_suite

def random_matched(orig_sd, ref_stats, seed):
    """Same tensors, same number of modified elements per tensor, same per-tensor L2 as the reference patch; random positions/directions."""
    g = torch.Generator().manual_seed(seed); new = {k: v.clone() for k, v in orig_sd.items()}
    for k, t in ref_stats["per_tensor"].items():
        W = new[k]; n = W.numel(); idx = torch.randperm(n, generator=g)[: t["n_changed"]]
        d = torch.randn(len(idx), generator=g); d = d / d.norm() * t["l2"]
        W.view(-1)[idx] += d.to(W.device)
    return new

def _rescale(orig_sd, new_sd, target_l2):
    if not target_l2: return new_sd
    cur = math.sqrt(sum(((new_sd[k] - orig_sd[k]).double() ** 2).sum().item() for k in orig_sd)); s = target_l2 / max(cur, 1e-12)
    return {k: orig_sd[k] + (new_sd[k] - orig_sd[k]) * s for k in orig_sd}

def heuristic(name, orig_sd, seed=0, strength=0.1, target_l2=None):
    g = torch.Generator().manual_seed(seed); new = {k: v.clone() for k, v in orig_sd.items()}
    if name == "scale_conv_layers":                       # global shrink of conv weights
        for k in ("conv1.weight", "conv2.weight", "conv3.weight"): new[k] *= 1 - strength
    elif name == "attenuate_filters":                     # attenuate the highest-norm conv3 filters (25%)
        W = new["conv3.weight"]; n = W.shape[0]; top = W.flatten(1).norm(dim=1).topk(max(1, n // 4)).indices; W[top] *= 1 - 3 * strength
    elif name == "head_row_scaling":                      # NON-uniform per-class logit-weight scaling
        new["fc.weight"] *= (1 + strength * (2 * torch.rand(10, 1, generator=g) - 1)).to(new["fc.weight"].device)
    elif name == "prune_small":                           # magnitude pruning of 10% of fc weights
        W = new["fc.weight"]; k = int(0.1 * W.numel()); thr = W.abs().flatten().kthvalue(k).values; W[W.abs() <= thr] = 0
    elif name == "uniform_logit_scale":                   # SANITY: argmax-invariant (clean acc & true robustness unchanged) -> masking control
        new["fc.weight"] *= 1 + strength; new["fc.bias"] *= 1 + strength
    else: raise ValueError(name)
    return _rescale(orig_sd, new, target_l2) if name != "uniform_logit_scale" else new

HEURISTICS = ["scale_conv_layers", "attenuate_filters", "head_row_scaling", "prune_small", "uniform_logit_scale"]

def adv_finetune(model, train, cfg, seed, epochs=1, lr=5e-4, eps=0.05, steps=5, batch=128):
    """Reference ONLY: gradient-based PGD adversarial fine-tuning (small budget)."""
    seed_everything(seed); m = copy.deepcopy(model); opt = torch.optim.Adam(m.parameters(), lr=lr)
    n = len(train); g = torch.Generator().manual_seed(seed); a = cfg["attack"] if "attack" in cfg else cfg
    for ep in range(epochs):
        perm = torch.randperm(n, generator=g).to(train.x.device)
        for i in range(0, n, batch):
            idx = perm[i:i + batch]; x, y = train.x[idx], train.y[idx]
            xa, _ = pgd_linf(m.eval(), x, y, eps, steps, 1, "ce", a["rel_step"], seed + i)
            m.train(); loss = F.cross_entropy(m(xa), y); opt.zero_grad(); loss.backward(); opt.step()
    return {k: v.detach().clone() for k, v in m.eval().state_dict().items()}

def blackbox_search(model, dev, cfg, seed, n_evals, rel=0.05, frac=0.1):
    """Derivative-free hill climbing with the SAME feedback (dev tier objective, n_evals candidate evaluations) as the feedback condition.
    Proposals: sparse Gaussian noise on random weight tensors, within the same patch limits. No gradients."""
    a = cfg["attack"] if "attack" in cfg else cfg; sel = a["selection"]; lim = cfg["patch_limits"]
    g = torch.Generator().manual_seed(seed); names = [n for n, _ in model.named_parameters()]
    orig = {k: v.detach().clone() for k, v in model.state_dict().items()}
    def score(sd):
        m = copy.deepcopy(model); m.load_state_dict(sd); r = evaluate_suite(m.eval(), dev.x, dev.y, a, "dev"); return r["clean"], r["robust"][sel["eps"]]
    best_sd, (bc, br) = orig, score(orig); c0 = bc; traj = [{"eval": 0, "clean": bc, "robust": br}]
    for t in range(1, n_evals + 1):
        cand = {k: v.clone() for k, v in best_sd.items()}
        for k in [names[i] for i in torch.randperm(len(names), generator=g)[: 2].tolist()]:
            W = cand[k]; mask = torch.rand(W.shape, generator=g) < frac
            W += (mask * torch.randn(W.shape, generator=g) * (rel * W.norm().item() / math.sqrt(max(mask.sum().item(), 1)))).to(W.device)
        st = edit_stats(orig, cand, set(names))
        if st["frac_changed"] > lim["max_changed_fraction"] or any(v["rel_l2"] > lim["max_rel_l2_per_tensor"] for v in st["per_tensor"].values()): continue
        c, r = score(cand); ok = c >= c0 - sel["max_clean_drop"]
        traj.append({"eval": t, "clean": c, "robust": r, "accepted": bool(ok and r > br)})
        if ok and r > br: best_sd, bc, br = cand, c, r
    return best_sd, traj

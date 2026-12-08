"""White-box L-inf attacks on the raw [0,1] pixel scale. The model normalises internally, so eps is in pixel units.
Attacks use input gradients (allowed for the evaluator; never exposed to the LLM)."""
import torch, torch.nn.functional as F

def _loss(logits, y, kind):
    if kind == "ce":
        return F.cross_entropy(logits, y, reduction="none")
    if kind == "margin":   # CW-style: best wrong logit - true logit (maximise)
        true = logits.gather(1, y[:, None])[:, 0]
        other = logits.masked_fill(F.one_hot(y, logits.shape[1]).bool(), float("-inf")).max(1).values
        return other - true
    raise ValueError(kind)

def _eps_t(eps, x):
    e = torch.as_tensor(eps, dtype=x.dtype, device=x.device)
    return e.view(-1, 1, 1, 1) if e.ndim else e

def fgsm(model, x, y, eps, loss="ce"):
    e = _eps_t(eps, x)
    x = x.clone().requires_grad_(True)
    g, = torch.autograd.grad(_loss(model(x), y, loss).sum(), x)
    return (x.detach() + e * g.sign()).clamp(0, 1)

def pgd_linf(model, x, y, eps, steps=20, restarts=1, loss="ce", rel_step=2.5, seed=0):
    """Untargeted PGD, random start, projection onto the eps-ball AND [0,1]. `eps` is a float or per-sample tensor.
    Returns (x_adv, fooled): the first adversarial iterate found per sample over all steps/restarts (worst case);
    samples misclassified when clean are 'fooled' with zero perturbation. Later restarts only attack samples not yet fooled
    (identical worst-case semantics, much cheaper)."""
    model.eval()
    e_all = _eps_t(eps, x)
    gen = torch.Generator(device=x.device).manual_seed(seed)
    with torch.no_grad():
        fooled = model(x).argmax(1) != y
    best = x.clone()
    for _ in range(restarts):
        act = (~fooled).nonzero().flatten()
        if len(act) == 0: break
        xs, ys = x[act], y[act]; e = e_all if e_all.ndim == 0 else e_all[act]; alpha = rel_step * e / steps
        xa = (xs + (torch.rand(xs.shape, generator=gen, device=x.device) * 2 - 1) * e).clamp(0, 1)
        done = torch.zeros(len(act), dtype=torch.bool, device=x.device)
        for _ in range(steps + 1):
            xa.requires_grad_(True)
            logits = model(xa)
            new = (logits.argmax(1) != ys) & ~done
            if new.any():
                best[act[new]] = xa.detach()[new]; done |= new
            if done.all(): break
            g, = torch.autograd.grad(_loss(logits, ys, loss).sum(), xa)
            xa = xa.detach() + alpha * g.sign()
            xa = torch.min(torch.max(xa, xs - e), xs + e).clamp(0, 1)
        fooled[act[done]] = True
    return best.detach(), fooled

def min_eps_search(model, x, y, eps_max=0.5, iters=10, steps=20, restarts=1, rel_step=2.5, seed=0):
    """Per-sample bisection with PGD. Returns (eps_hat, censored). eps_hat is an ATTACK-BASED UPPER BOUND on the true
    minimal adversarial eps (a stronger attack could find smaller); NOT a certificate. Clean-misclassified -> 0;
    samples PGD cannot fool at eps_max are censored (eps_hat = eps_max, censored=True)."""
    B = len(y)
    with torch.no_grad():
        wrong = model(x).argmax(1) != y
    lo = torch.zeros(B, device=x.device); hi = torch.full((B,), eps_max, device=x.device)
    _, ok = pgd_linf(model, x, y, hi, steps, restarts, "ce", rel_step, seed)
    censored = ~ok
    for i in range(iters):
        mid = (lo + hi) / 2
        _, s = pgd_linf(model, x, y, mid, steps, restarts, "ce", rel_step, seed + 1 + i)
        hi = torch.where(s & ~censored, mid, hi); lo = torch.where(~s & ~censored, mid, lo)
    hi = torch.where(wrong, torch.zeros_like(hi), hi)
    return hi, censored & ~wrong

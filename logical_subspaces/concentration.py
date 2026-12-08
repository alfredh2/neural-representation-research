"""Concentration and signed-reconstruction statistics of per-unit contributions."""
import numpy as np
import torch


def _p(x: torch.Tensor) -> torch.Tensor:
    a = x.abs().double()
    return a / a.sum()


def topk_abs_share(delta: torch.Tensor, k) -> torch.Tensor:
    """Share of sum|Delta| held by the k largest |Delta| (k may be a list). Works on (..., m)."""
    a = delta.abs().double()
    s, _ = a.sort(-1, descending=True)
    c = s.cumsum(-1) / a.sum(-1, keepdim=True)
    return c[..., (torch.as_tensor(k) - 1).long()] if not isinstance(k, int) else c[..., k - 1]


def n_eff(delta: torch.Tensor) -> torch.Tensor:
    p = _p(delta) if delta.dim() == 1 else delta.abs().double() / delta.abs().double().sum(-1, keepdim=True)
    return 1.0 / (p ** 2).sum(-1)


def exp_entropy(delta: torch.Tensor) -> torch.Tensor:
    p = delta.abs().double() / delta.abs().double().sum(-1, keepdim=True)
    return torch.exp(-(p * torch.log(p.clamp_min(1e-300))).sum(-1))


def gini(delta: torch.Tensor) -> torch.Tensor:
    a, _ = delta.abs().double().sort(-1)
    m = a.shape[-1]
    idx = torch.arange(1, m + 1, device=a.device, dtype=torch.float64)
    return (2 * (idx * a).sum(-1) / (m * a.sum(-1))) - (m + 1) / m


def concentration_summary(delta: torch.Tensor, fracs=(0.001, 0.01, 0.05, 0.10)) -> dict:
    m = delta.shape[-1]
    out = {f"top{f * 100:g}%": topk_abs_share(delta, max(1, int(round(f * m)))) for f in fracs}
    out.update(n_eff=n_eff(delta), exp_entropy=exp_entropy(delta), gini=gini(delta))
    return out


def signed_reconstruction(delta: torch.Tensor, idx: torch.Tensor) -> dict:
    """Top-set signed partial sum vs net class difference D = sum Delta."""
    D = delta.double().sum()
    part = delta.double()[idx].sum()
    return dict(D=float(D), partial=float(part), frac=float(part / D) if D != 0 else float("nan"), error=float(abs(D - part)))


def cancellation_index(delta: torch.Tensor) -> dict:
    d = delta.double()
    pos, neg = d.clamp_min(0).sum(), (-d).clamp_min(0).sum()
    return dict(kappa=float(d.abs().sum() / (pos - neg).abs()) if pos != neg else float("inf"), pos_mass=float(pos), neg_mass=float(neg))


def per_example_r2(S_train: torch.Tensor, S_test: torch.Tensor, idx: torch.Tensor) -> dict:
    """S_*: (n, m) per-example unit contributions s_ij. Target y_i = sum_j s_ij; prediction = sum_{j in S} s_ij + train-mean of the rest."""
    mask = torch.zeros(S_train.shape[1], dtype=torch.bool, device=S_train.device)
    mask[idx] = True
    c = S_train[:, ~mask].double().sum(1).mean()
    y = S_test.double().sum(1)
    yhat = S_test[:, mask].double().sum(1) + c
    r2 = 1 - ((y - yhat) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    corr = torch.corrcoef(torch.stack([y, yhat]))[0, 1]
    return dict(r2=float(r2), corr=float(corr))


def per_example_kappa(S: torch.Tensor) -> torch.Tensor:
    return S.abs().double().sum(1) / S.double().sum(1).abs().clamp_min(1e-12)


def empirical_p(native: float, controls) -> float:
    """One-sided empirical p that a control draw >= native: (1 + #{c >= native}) / (n + 1)."""
    c = np.asarray(controls, float)
    return float((1 + (c >= native).sum()) / (len(c) + 1))


def bootstrap_ci(x, stat=np.mean, n=1000, seed=0, alpha=0.05):
    x = np.asarray(x)
    rng = np.random.default_rng(seed)
    v = np.array([stat(x[rng.integers(0, len(x), len(x))]) for _ in range(n)])
    return float(np.quantile(v, alpha / 2)), float(np.quantile(v, 1 - alpha / 2))


def contrast_weights(y: torch.Tensor) -> torch.Tensor:
    """(n,) bool -> (n,) weights w with w @ A = mean(A[y]) - mean(A[~y])."""
    y = y.bool()
    return y.float() / y.sum() - (~y).float() / (~y).sum()


def pooled_stats(D_tr: torch.Tensor, D_te: torch.Tensor, q: int, k_recon=(512,)) -> dict:
    """D_tr, D_te: (M,) pooled contributions Delta_j = delta_j * g_j from the training / held-out split. Ranking by |D_tr|; evaluation on D_te."""
    absr = D_tr.abs(); idx = absr.topk(q).indices
    same = absr[idx].sum() / absr.sum().clamp_min(1e-30)
    ate = D_te.abs(); share = ate[idx].sum() / ate.sum().clamp_min(1e-30)
    pte = ate / ate.sum().clamp_min(1e-30); ptr = absr / absr.sum().clamp_min(1e-30)
    order = absr.argsort(descending=True); net = D_te.sum()
    cs = D_te[order].cumsum(0)
    out = dict(share_same=float(same), share_heldout=float(share), neff_heldout=float(1 / (pte ** 2).sum()), neff_train=float(1 / (ptr ** 2).sum()),
               net_over_abs=float(net.abs() / ate.sum().clamp_min(1e-30)), net=float(net))
    for k in k_recon:
        out[f"recon_{k}"] = float(cs[min(k, len(cs)) - 1] / net) if net.abs() > 1e-12 else float("nan")
    if net.abs() > 1e-12:
        r = cs / net; hit = (r >= 0.9).nonzero()
        out["k90"] = int(hit[0, 0]) + 1 if len(hit) else None
    else:
        out["k90"] = None
    return out


def haar_orthogonal(m: int, seed: int, device="cuda"):
    g = torch.Generator(device=device).manual_seed(seed)
    Q, R = torch.linalg.qr(torch.randn(m, m, generator=g, device=device))
    return Q * torch.sign(torch.diagonal(R)).unsqueeze(0)


def completed_basis(V: torch.Tensor, seed: int, device="cuda") -> torch.Tensor:
    """Orthonormal basis B (m x m) whose first r columns are the orthonormal columns of V (m x r) and whose remaining columns are a Haar-random
    orthonormal completion of the orthogonal complement. Rotated coordinates of a vector x are B^T x."""
    m, r = V.shape
    g = torch.Generator(device=device).manual_seed(seed)
    X = torch.randn(m, m - r, generator=g, device=device)
    X = X - V @ (V.T @ X)
    X = X - V @ (V.T @ X)
    Q, _ = torch.linalg.qr(X)
    return torch.cat([V, Q], 1)

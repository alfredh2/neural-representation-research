"""Native MLP units: layerwise decomposition of the verdict write, unit ablation, Haar rotations."""
import numpy as np
import torch
from contextlib import contextmanager

from .model import capture_residual, encode, format_prompt


def _at(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """x[b, pos[b]] for x of shape (B, T, ...)."""
    return x[torch.arange(x.shape[0], device=x.device), pos]


def layers_below(model, residual_index: int):
    if not 1 <= residual_index <= model.config.num_hidden_layers - 1:
        raise ValueError(residual_index)
    return list(range(residual_index))  # module indices 0..residual_index-1 write into hidden_states[residual_index]


def unit_gain(model, layer: int, d: torch.Tensor) -> torch.Tensor:
    """g^l = W_down^T d  (fp32): direct contribution of unit j is a_j * g_j."""
    W = model.model.layers[layer].mlp.down_proj.weight
    return W.float().T @ d.to(W.device).float()


@torch.no_grad()
def layerwise_pass(model, tok, texts, accept, d, residual_index, *, device="cuda", batch_size=16, keep_acts_layers=(), enable_thinking=False, position="last"):
    """One truncated forward over `texts`. Returns
       comps: emb (N,), attn (N,L), mlp (N,L), resid (N,)   -- d . (component at last position), fp32
       mean_acc/mean_rej: (L, m) class means of the down_proj input (last position)
       acts: {layer: (N, m) bf16 cpu} for keep_acts_layers
    accept: bool array (N,) of semantic labels. position: "last" (final prompt token) or "concl" (last token of the user message, the
    sentence-final token of the conclusion).
    """
    L = layers_below(model, residual_index)
    d = d.to(device).float()
    N, m = len(texts), model.config.intermediate_size
    accept = np.asarray(accept, bool)
    comps = dict(emb=np.zeros(N), attn=np.zeros((N, len(L))), mlp=np.zeros((N, len(L))), resid=np.zeros(N))
    sums = {c: torch.zeros(len(L), m, dtype=torch.float64, device=device) for c in (True, False)}
    acts = {l: torch.zeros(N, m, dtype=torch.bfloat16) for l in keep_acts_layers}
    prompts = [format_prompt(tok, t, enable_thinking) for t in texts]
    order = sorted(range(N), key=lambda i: len(prompts[i]))
    cur = {}
    st = {}
    handles = []
    im_end = tok.convert_tokens_to_ids("<|im_end|>")
    layers = model.model.layers
    handles.append(model.model.embed_tokens.register_forward_hook(lambda mod, i, o: cur.__setitem__("emb", (_at(o, st["pos"]).float() @ d))))
    for li, l in enumerate(L):
        handles.append(layers[l].self_attn.register_forward_hook(
            lambda mod, i, o, li=li: cur.__setitem__(("attn", li), _at(o[0] if isinstance(o, tuple) else o, st["pos"]).float() @ d)))
        handles.append(layers[l].mlp.register_forward_hook(lambda mod, i, o, li=li: cur.__setitem__(("mlp", li), _at(o, st["pos"]).float() @ d)))
        handles.append(layers[l].mlp.down_proj.register_forward_pre_hook(lambda mod, i, li=li: cur.__setitem__(("a", li), _at(i[0], st["pos"]).float())))
    saved = model.model.layers
    model.model.layers = saved[:residual_index]
    try:
        for s in range(0, N, batch_size):
            idx = order[s:s + batch_size]
            ids, mask, pos = encode(tok, [prompts[i] for i in idx], device)
            st["pos"] = (ids.shape[1] - 1) * torch.ones(len(idx), dtype=torch.long, device=device) if position == "last" else (ids == im_end).float().argmax(-1) - 1
            sink = []
            with capture_residual(model, residual_index, sink):
                model.model(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=False)
            comps["resid"][idx] = (_at(sink[0], st["pos"]).float() @ d).cpu().numpy()
            comps["emb"][idx] = cur["emb"].cpu().numpy()
            acc_t = torch.tensor(accept[idx], device=device)
            for li, l in enumerate(L):
                comps["attn"][idx, li] = cur[("attn", li)].cpu().numpy()
                comps["mlp"][idx, li] = cur[("mlp", li)].cpu().numpy()
                a = cur[("a", li)]
                sums[True][li] += a[acc_t].double().sum(0)
                sums[False][li] += a[~acc_t].double().sum(0)
                if l in acts:
                    acts[l][idx] = a.to(torch.bfloat16).cpu()
    finally:
        model.model.layers = saved
        for h in handles:
            h.remove()
    n_acc, n_rej = int(accept.sum()), int((~accept).sum())
    return dict(comps=comps, mean_acc=(sums[True] / n_acc).float().cpu(), mean_rej=(sums[False] / n_rej).float().cpu(), acts=acts, layers=L)


def class_difference_table(comps, accept) -> dict:
    """Signed class differences (accept - reject) of each component's contribution to c, per layer, plus identity error."""
    accept = np.asarray(accept, bool)
    diff = lambda x: x[accept].mean(0) - x[~accept].mean(0)
    recon = comps["emb"] + comps["attn"].sum(1) + comps["mlp"].sum(1)
    return dict(emb=float(diff(comps["emb"])), attn=diff(comps["attn"]), mlp=diff(comps["mlp"]), resid=float(diff(comps["resid"])),
                identity_max_abs_err=float(np.abs(recon - comps["resid"]).max()), resid_std=float(comps["resid"].std()))


class AblationRecord:
    def __init__(self):
        self.direct = {}  # layer -> list of (B,) tensors (last position)

    def total_direct(self) -> torch.Tensor:
        parts = [torch.cat(v) for v in self.direct.values()]
        return sum(parts) if parts else None


@contextmanager
def unit_ablation(model, spec: dict, residual_index: int, gains: dict | None = None, position: str = "all", record: AblationRecord | None = None):
    """spec[layer] is either
         dict(idx=LongTensor(k), repl=Tensor(k))                      native units: a_idx <- repl
         dict(RS=Tensor(k, m), abar=Tensor(m))                         rotated coords (rows of R): a <- a - ((a - abar) RS^T) RS
       gains[layer] = g^l (needed only for `record`)."""
    if position not in ("all", "last"):
        raise ValueError(position)
    handles = []
    for l, sp in spec.items():
        if not 0 <= l < residual_index:
            raise ValueError(f"layer {l} cannot write into hidden_states[{residual_index}]")

        def hook(mod, inp, l=l, sp=sp):
            a = inp[0]
            af = a.float()
            if "idx" in sp:
                idx, repl = sp["idx"].to(a.device), sp["repl"].to(a.device).float()
                new = af.clone()
                part = new[:, -1:] if position == "last" else new  # view: in-place write below modifies `new` only
                part[..., idx] = repl
                if record is not None and gains is not None:
                    record.direct.setdefault(l, []).append(-((af[:, -1, idx] - repl) * gains[l][idx].to(a.device)).sum(-1))
            else:
                RS, abar = sp["RS"].to(a.device).float(), sp["abar"].to(a.device).float()
                new = af.clone()
                part = new[:, -1:] if position == "last" else new
                coef = (part - abar) @ RS.T
                part -= coef @ RS
                if record is not None and gains is not None:
                    c_last = (af[:, -1] - abar) @ RS.T
                    record.direct.setdefault(l, []).append(-(c_last @ (RS @ gains[l].to(a.device).float())))
            return (new.to(a.dtype),) + tuple(inp[1:])

        handles.append(model.model.layers[l].mlp.down_proj.register_forward_pre_hook(hook))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


# ---- unit sets and matched controls --------------------------------------------------------------------------------
def to_spec(unit_layers: np.ndarray, unit_idx: np.ndarray, abar: dict, device) -> dict:
    """Group a flat set of (layer, index) into per-layer mean-replacement specs."""
    spec = {}
    for l in np.unique(unit_layers):
        idx = torch.as_tensor(unit_idx[unit_layers == l], dtype=torch.long)
        spec[int(l)] = dict(idx=idx.to(device), repl=abar[int(l)].to(device)[idx.to(device)])
    return spec


def random_units(layer_counts: dict, m: int, rng, exclude: dict | None = None):
    ls, ix = [], []
    for l, k in layer_counts.items():
        pool = np.setdiff1d(np.arange(m), (exclude or {}).get(l, np.array([], int)))
        ix.append(rng.choice(pool, k, replace=False)); ls.append(np.full(k, l))
    return np.concatenate(ls), np.concatenate(ix)


def matched_units(native_layers, native_idx, feat: dict, rng, exclude_native=True, n_cand: int = 1):
    """For every native unit pick a distinct unit of the same layer whose feature vector (rows of feat[l], shape (m, f), pre-standardised)
    is nearest among units not in the native set; sampling without replacement. Used for activation- and alignment-matched controls."""
    ls, ix = [], []
    for l in np.unique(native_layers):
        nat = native_idx[native_layers == l]
        F = feat[int(l)]
        used = np.zeros(F.shape[0], bool)
        if exclude_native:
            used[nat] = True
        for j in rng.permutation(nat):
            d = ((F - F[j]) ** 2).sum(1)
            d[used] = np.inf
            cand = np.argsort(d)[:max(1, n_cand)]
            c = int(rng.choice(cand))
            used[c] = True
            ls.append(l); ix.append(c)
    return np.array(ls), np.array(ix)


def haar_orthogonal(m: int, seed: int, device="cuda", dtype=torch.float32) -> torch.Tensor:
    g = torch.Generator(device=device).manual_seed(seed)
    A = torch.randn(m, m, generator=g, device=device, dtype=dtype)
    Q, R = torch.linalg.qr(A)
    return Q * torch.sign(torch.diagonal(R)).unsqueeze(0)


def two_frame_pair(delta: torch.Tensor, g: torch.Tensor, n: int, seed: int):
    """n draws of (R delta, R g) for R ~ Haar(O(m)). Uses: R delta_hat = u1, R g_perp_hat = u2 with (u1, u2) a Haar-random
    orthonormal 2-frame (QR of a 2-column Gaussian). Returns two (n, m) tensors."""
    dev, m = delta.device, delta.numel()
    delta, g = delta.double(), g.double()
    nd = delta.norm()
    dh = delta / nd
    par = g @ dh
    gp = g - par * dh
    ngp = gp.norm()
    gen = torch.Generator(device=dev).manual_seed(seed)
    X = torch.randn(n, m, 2, generator=gen, device=dev, dtype=torch.float64)
    Q, R = torch.linalg.qr(X)
    Q = Q * torch.sign(torch.diagonal(R, dim1=-2, dim2=-1)).unsqueeze(-2)
    u1, u2 = Q[..., 0], Q[..., 1]
    return (nd * u1).float(), (par * u1 + ngp * u2).float()


class StructuredRotation:
    """y = P_r B_r ... P_1 B_1 x : `rounds` of (random permutation, then independent Haar blocks of size `block`)."""

    def __init__(self, m: int, seed: int, block: int = 1024, rounds: int = 3, device="cuda"):
        assert m % block == 0
        self.m, self.block, self.nb, self.device = m, block, m // block, device
        g = torch.Generator(device="cpu").manual_seed(seed)
        self.perms = [torch.randperm(m, generator=g).to(device) for _ in range(rounds)]
        self.blocks = []
        for _ in range(rounds):
            A = torch.randn(self.nb, block, block, generator=g)
            Q, R = torch.linalg.qr(A)
            self.blocks.append((Q * torch.sign(torch.diagonal(R, dim1=-2, dim2=-1)).unsqueeze(-2)).to(device))

    def apply(self, X: torch.Tensor) -> torch.Tensor:
        shp = X.shape
        for perm, Q in zip(self.perms, self.blocks):
            X = X[..., perm].reshape(*shp[:-1], self.nb, self.block)
            X = torch.einsum("bji,...bi->...bj", Q.to(X.dtype), X).reshape(shp)
        return X

    def matrix(self) -> torch.Tensor:
        return self.apply(torch.eye(self.m, device=self.device)).T  # columns = images of basis vectors -> R


def rotated_class_difference(R_delta: torch.Tensor, R_g: torch.Tensor) -> torch.Tensor:
    """Class-difference contributions in rotated coordinates: Delta_rot_j = (R delta)_j (R g)_j (class means are linear in a)."""
    return R_delta * R_g

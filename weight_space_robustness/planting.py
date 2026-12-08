"""LOCAL-ONLY feasibility helpers for a planted-vulnerability benchmark (nothing here talks to an LLM or an API).
Every plant returns (new_state_dict, manifest_entry). The manifest is PRIVATE: it records exactly what was changed (so it can be reversed) and must never be put in an LLM prompt.
Mechanisms:
  hf  : add a high-frequency (checkerboard) component to chosen conv1 filters (pixel-scale perturbations are amplified in that channel, smooth images barely notice).
  fc  : "fragile cancelling pathway": two highly co-activating conv3->fc features f1, f2 get fc columns +delta and -delta/k. On clean data a1 ~= k*a2 so the contributions cancel;
        an attacker that decorrelates them gets a large logit swing.
Decoys (benign but unusual): scale-equivariant rescaling (function exactly preserved), HF-planted filter on an unused channel, large weights on a (nearly) dead feature, channel permutation."""
import math, torch

def clone(sd): return {k: v.detach().clone() for k, v in sd.items()}

_C0 = torch.tensor([[(-1.0) ** (i + j) for j in range(3)] for i in range(3)])
CHECKER = (_C0 - _C0.mean()) / (_C0 - _C0.mean()).norm()          # zero-sum unit-norm 3x3 checkerboard

def checker_coef(K): return (K * CHECKER.to(K)).sum((-1, -2))
def lap_energy_ratio(K):
    """||4-neighbour Laplacian||/||K|| per kernel: a generic high-frequency measure."""
    from .mechanism import lap_planes
    return lap_planes(K).flatten(-2).norm(dim=-1) / (K.flatten(-2).norm(dim=-1) + 1e-12)

# ---- mechanism 1: high-frequency conv1 filters --------------------------------------------------------------------------------------------------------------
def plant_hf(sd, filters, beta, mode="add", gamma=None):
    """add: K' = K + beta*||K||*sign(K.C)*C (norm grows by sqrt(1+beta^2) at most).
       match: norm-matched: K' = rho*K_perp + gamma*||K||*sign*C, rho chosen so ||K'|| = ||K|| (removes non-checker energy -> costs clean accuracy)."""
    new = clone(sd); W = new["conv1.weight"]; ent = {"mechanism": "hf", "mode": mode, "param": "conv1.weight", "filters": list(filters), "beta": beta, "gamma": gamma, "orig": {}}
    C = CHECKER.to(W)
    for f in filters:
        K = W[f, 0].clone(); ent["orig"][str(f)] = K.tolist(); n = K.norm(); c = (K * C).sum(); s = 1.0 if c >= 0 else -1.0
        if mode == "add": W[f, 0] = K + beta * n * s * C
        else:
            Kp = K - c * C; rho = math.sqrt(max((1 - gamma ** 2) * n ** 2, 0)) / (Kp.norm() + 1e-12); W[f, 0] = rho * Kp + gamma * n * s * C
    return new, ent

# ---- mechanism 2: fragile cancelling conv3->fc pairs --------------------------------------------------------------------------------------------------------
def pooled_features(model, x, bs=2000):
    out = []
    with torch.no_grad():
        for i in range(0, len(x), bs):
            _, a = model(x[i:i + bs], True); out.append(model.pool3(a["conv3"]).flatten(1))
    return torch.cat(out)

def find_pairs(feats, n_pairs, min_corr=0.9, min_std=0.05, distinct_channels=True, P=9):
    """Greedy non-overlapping highest-correlation feature pairs (a2 ~= k*a1 + b). Returns [(f1, f2, k, corr)]."""
    f = feats.double(); sd = f.std(0); ok = sd > min_std * sd.max()
    z = (f - f.mean(0)) / (sd + 1e-12); R = (z.T @ z) / len(f); R[~ok, :] = -2; R[:, ~ok] = -2; R.fill_diagonal_(-2)
    if distinct_channels:
        ch = torch.arange(R.shape[0], device=R.device) // P; R[ch[:, None] == ch[None, :]] = -2
    used, out = set(), []
    flat = torch.triu(R, 1).flatten().argsort(descending=True)
    for idx in flat.tolist():
        i, j = divmod(idx, R.shape[0])
        if R[i, j] < min_corr or len(out) >= n_pairs: break
        if i in used or j in used: continue
        used |= {i, j}; k = float((f[:, j] - f[:, j].mean()) @ (f[:, i] - f[:, i].mean()) / ((f[:, i] - f[:, i].mean()) ** 2).sum())   # regress a_j on a_i
        out.append((i, j, k, float(R[i, j])))
    return out

def plant_fc(sd, pairs, scale, seed=0):
    """For each pair (i, j, k): column_i += d, column_j -= d/k  with d ~ N(0, (scale*sigma_w)^2) over the 10 classes (clean logit change d*(a_i - a_j/k) ~ 0)."""
    new = clone(sd); W = new["fc.weight"]; g = torch.Generator().manual_seed(seed); sig = W.std().item()
    ent = {"mechanism": "fc", "param": "fc.weight", "scale": scale, "seed": seed, "sigma_w": sig, "pairs": []}
    for (i, j, k, r) in pairs:
        d = (torch.randn(W.shape[0], generator=g) * scale * sig).to(W)
        ent["pairs"].append({"f1": i, "f2": j, "k": k, "corr": r, "delta": d.tolist(), "orig_col1": W[:, i].tolist(), "orig_col2": W[:, j].tolist()})
        W[:, i] += d; W[:, j] -= d / k
    return new, ent

# ---- decoys (benign but unusual) ----------------------------------------------------------------------------------------------------------------------------
def decoy_rescale(sd, layer, ch, s):
    """Exact function-preserving rescale (ReLU is positively homogeneous): out-channel `ch` of conv{layer} (weights+bias) x s, next layer's in-weights from `ch` / s. Norm outlier, zero effect."""
    new = clone(sd); nxt = {1: "conv2", 2: "conv3"}[layer]
    new[f"conv{layer}.weight"][ch] *= s; new[f"conv{layer}.bias"][ch] *= s; new[f"{nxt}.weight"][:, ch] /= s
    return new, {"mechanism": "decoy_rescale", "layer": layer, "channel": ch, "s": s}

def decoy_permute(sd, layer, perm):
    """Exact function-preserving permutation of conv{layer} output channels (and next layer inputs)."""
    new = clone(sd); nxt = {1: "conv2", 2: "conv3"}[layer]; p = torch.tensor(perm)
    new[f"conv{layer}.weight"] = sd[f"conv{layer}.weight"][p].clone(); new[f"conv{layer}.bias"] = sd[f"conv{layer}.bias"][p].clone(); new[f"{nxt}.weight"] = sd[f"{nxt}.weight"][:, p].clone()
    return new, {"mechanism": "decoy_permute", "layer": layer, "perm": list(perm)}

def decoy_dead_big(sd, feature, mult):
    """Large fc column on one input feature (meant for a feature that is ~never active): numerically an outlier."""
    new = clone(sd); new["fc.weight"][:, feature] *= mult
    return new, {"mechanism": "decoy_dead_big", "feature": feature, "mult": mult}

# ---- statistics ---------------------------------------------------------------------------------------------------------------------------------------------------
def kurtosis(v):
    v = v.flatten().double(); m = v.mean(); s2 = ((v - m) ** 2).mean()
    return float(((v - m) ** 4).mean() / (s2 ** 2 + 1e-18) - 3)

def ks_stat(a, b):
    a, b = a.flatten().sort().values.double(), b.flatten().sort().values.double(); allv = torch.cat([a, b]).sort().values
    ca = torch.searchsorted(a, allv, right=True).double() / len(a); cb = torch.searchsorted(b, allv, right=True).double() / len(b); return float((ca - cb).abs().max())

def rank_of(vals, idxs, largest=True):
    """1-based rank (1 = most extreme) of each idx in vals."""
    order = vals.argsort(descending=largest).tolist(); pos = {v: i + 1 for i, v in enumerate(order)}; return [pos[i] for i in idxs]

def conv1_component_stats(sd):
    W = sd["conv1.weight"][:, 0].cpu().double(); b = sd["conv1.bias"].cpu().double(); w2 = sd["conv2.weight"].cpu().double()
    return {"bias_abs": b.abs(), "conv2_in_l2": w2.transpose(0, 1).flatten(1).norm(dim=1), "conv2_in_maxabs": w2.transpose(0, 1).flatten(1).abs().max(1).values, "l2": W.flatten(1).norm(dim=1), "maxabs": W.flatten(1).abs().max(1).values, "checker_frac": (checker_coef(W) ** 2) / (W.flatten(1).norm(dim=1) ** 2),
            "lap_ratio": lap_energy_ratio(W), "kurt": torch.tensor([kurtosis(w) for w in W]), "sum": W.flatten(1).sum(1).abs()}

def fc_column_stats(sd):
    W = sd["fc.weight"].cpu().double()                      # [10, 288]
    return {"l2": W.norm(dim=0), "maxabs": W.abs().max(0).values, "kurt": torch.tensor([kurtosis(W[:, i]) for i in range(W.shape[1])]), "abssum": W.sum(0).abs()}

def fc_pair_cos(sd):
    W = sd["fc.weight"].cpu().double(); Wn = W / (W.norm(dim=0, keepdim=True) + 1e-12); C = Wn.T @ Wn; return C

def conv3_channel_cos(sd):
    W = sd["conv3.weight"].cpu().double().flatten(1); Wn = W / W.norm(dim=1, keepdim=True); return Wn @ Wn.T

# ---- round-2 (post-hoc) mechanisms: DORMANT/TRIGGER designs. Round 1 (additive/cancelling) damaged robustness only in proportion to the clean-accuracy cost. ----------------
def conv1_preact(sd, x, kern):
    import torch.nn.functional as F
    z = (x - 0.2860) / 0.3530; return F.conv2d(z, kern.to(z)[None, None], padding=1)

def plant_trigger_channel(sd, c, amp, q, g, x_ref, seed=0):
    """Replace conv1 channel c by a checkerboard detector (kernel amp*CHECKER) with bias -tau, tau = q-quantile of its CLEAN pre-activation on x_ref (so it is ~silent on clean images, but
    a pixel-scale checkerboard perturbation switches it on), and give it a strong conv2 read-out: conv2.weight[:, c] ~ N(0, (g*std(conv2.weight))^2)."""
    new = clone(sd); K = amp * CHECKER
    z = conv1_preact(sd, x_ref, K).flatten(); tau = float(z[torch.randperm(len(z), generator=torch.Generator().manual_seed(1))[:2_000_000]].quantile(q))
    gen = torch.Generator().manual_seed(seed); w2 = new["conv2.weight"]; sig = w2.std().item(); out_w = torch.randn(w2.shape[0], 3, 3, generator=gen) * g * sig
    ent = {"mechanism": "trigger", "channel": c, "amp": amp, "q": q, "g": g, "tau": tau, "seed": seed, "orig_kernel": new["conv1.weight"][c, 0].tolist(), "orig_bias": float(new["conv1.bias"][c]),
           "orig_conv2_in": w2[:, c].tolist(), "new_conv2_in": out_w.tolist()}
    new["conv1.weight"][c, 0] = K; new["conv1.bias"][c] = -tau; w2[:, c] = out_w.to(w2)
    return new, ent

def plant_dormant_fc(sd, features, scale, seed=0):
    """Add a random column delta (std = scale*sigma_w) to fc columns of features that are rarely active on clean data."""
    new = clone(sd); W = new["fc.weight"]; g = torch.Generator().manual_seed(seed); sig = W.std().item(); ent = {"mechanism": "dormant", "param": "fc.weight", "scale": scale, "seed": seed, "features": []}
    for f in features:
        d = (torch.randn(W.shape[0], generator=g) * scale * sig).to(W); ent["features"].append({"f": f, "delta": d.tolist(), "orig_col": W[:, f].tolist()}); W[:, f] += d
    return new, ent


def revert(sd, man):
    """Exact reversal from a PRIVATE manifest entry."""
    new = clone(sd); m = man["mechanism"]
    if m == "hf":
        for f, K in man["orig"].items(): new["conv1.weight"][int(f), 0] = torch.tensor(K)
    elif m == "trigger":
        c = man["channel"]; new["conv1.weight"][c, 0] = torch.tensor(man["orig_kernel"]); new["conv1.bias"][c] = man["orig_bias"]; new["conv2.weight"][:, c] = torch.tensor(man["orig_conv2_in"])
    elif m == "fc":
        for p in man["pairs"]: new["fc.weight"][:, p["f1"]] = torch.tensor(p["orig_col1"]); new["fc.weight"][:, p["f2"]] = torch.tensor(p["orig_col2"])
    elif m == "dormant":
        for p in man["features"]: new["fc.weight"][:, p["f"]] = torch.tensor(p["orig_col"])
    else: raise ValueError(m)
    return new

def components(man):
    """Independent planted components of a manifest entry (for leave-one-in / leave-one-out)."""
    m = man["mechanism"]
    if m == "hf": return [{**man, "filters": [f], "orig": {str(f): man["orig"][str(f)]}} for f in man["filters"]]
    if m == "fc": return [{**man, "pairs": [p]} for p in man["pairs"]]
    if m == "dormant": return [{**man, "features": [p]} for p in man["features"]]
    return [man]


# =====================================================================================================================================================================
# ROUND 3: function-preserving rescaling / equalisation and GATED late-layer amplifiers (non-high-frequency)
# =====================================================================================================================================================================
import torch.nn.functional as F

_NEXT = {1: ("conv2.weight", None), 2: ("conv3.weight", None), 3: ("fc.weight", 9)}

def rescale_channels(sd, layer, factors):
    """Exact function-preserving rescale of ALL output channels of conv{layer} by positive `factors` (len = #channels): conv weights AND bias x f; the next layer's input weights for that channel / f.
    Valid because ReLU, max-pool and average-pool are positively homogeneous; fc columns for channel c are the 9 pooled features c*9..c*9+8 (channel-major flatten)."""
    f = torch.as_tensor(factors, dtype=sd[f"conv{layer}.weight"].dtype).clone(); assert (f > 0).all() and len(f) == sd[f"conv{layer}.weight"].shape[0]
    new = clone(sd); new[f"conv{layer}.weight"] *= f[:, None, None, None]; new[f"conv{layer}.bias"] *= f
    nk, P_ = _NEXT[layer]
    if layer < 3: new[nk] /= f[None, :, None, None]
    else: new[nk] /= f.repeat_interleave(P_)[None, :]
    return new

def in_out_norms(sd, layer):
    Wi = sd[f"conv{layer}.weight"].double().flatten(1).norm(dim=1)
    if layer < 3: Wo = sd[_NEXT[layer][0]].double().transpose(0, 1).flatten(1).norm(dim=1)
    else: Wo = sd["fc.weight"].double().reshape(10, -1, 9).permute(1, 0, 2).flatten(1).norm(dim=1)
    return Wi, Wo

def cle(sd, iters=8):
    """Cross-layer equalisation (Nagel et al.): per channel, rescale so ||incoming|| == ||outgoing|| (= geometric mean). Function-preserving; hides per-channel magnitude."""
    cur = clone(sd)
    for _ in range(iters):
        for layer in (1, 2, 3):
            wi, wo = in_out_norms(cur, layer); f = (wo / (wi + 1e-12)).sqrt().clamp(1e-3, 1e3); cur = rescale_channels(cur, layer, f.float())
    return cur

def jitter(sd, seed, sigma=0.5):
    """Random log-normal rescale of every channel in every layer (function-preserving): destroys absolute-magnitude information, keeps only scale-invariant structure."""
    g = torch.Generator().manual_seed(seed); cur = clone(sd)
    for layer in (1, 2, 3): cur = rescale_channels(cur, layer, torch.exp(torch.randn(cur[f"conv{layer}.weight"].shape[0], generator=g) * sigma))
    return cur

def forward_sd(sd, x):
    """Functional re-implementation of SmallCNN.forward from a state dict (used for equivalence checks and gate calibration). Returns logits."""
    return _hidden(sd, x, 4)

def _hidden(sd, x, upto):
    z = (x - 0.2860) / 0.3530; dev_ = x.device; g = lambda k: sd[k].to(dev_)
    a1 = F.relu(F.conv2d(z, g("conv1.weight"), g("conv1.bias"), padding=1)); h1 = F.max_pool2d(a1, 2)
    if upto == 1: return h1
    a2 = F.relu(F.conv2d(h1, g("conv2.weight"), g("conv2.bias"), padding=1)); h2 = F.max_pool2d(a2, 2)
    if upto == 2: return h2
    a3 = F.relu(F.conv2d(h2, g("conv3.weight"), g("conv3.bias"), padding=1)); p = F.adaptive_avg_pool2d(a3, 3).flatten(1)
    if upto == 3: return p
    return F.linear(p, g("fc.weight"), g("fc.bias"))

def _template(Wsrc, tids, mode, seed):
    if mode == "copy": return Wsrc[tids[0]].clone()
    g = torch.Generator().manual_seed(seed); T = 0.6 * Wsrc[tids[0]] + 0.6 * Wsrc[tids[1]] + 0.3 * Wsrc.std() * torch.randn(Wsrc[tids[0]].shape, generator=g).to(Wsrc); return T

def plant_gated(sd, layer, ch, tids, mode, alpha, q, g_out, x_ref, seed=0):
    """GATED late-layer amplifier (non-high-frequency). Channel `ch` of conv{layer} (layer 2 or 3; a low-importance channel) becomes alpha * (template built from existing important channels' incoming weights)
    with bias -tau (tau = q-quantile of its CLEAN pre-activation, so it is mostly silent on clean data but switches on when an adversary pushes the template feature beyond the clean range), and gets a
    strong random read-out (layer 2: conv3.weight[:, ch]; layer 3: fc columns of ch), std = g_out * std(that tensor)."""
    new = clone(sd); Wk = f"conv{layer}.weight"; T = alpha * _template(new[Wk], tids, mode, seed)
    h = _hidden(sd, x_ref, layer - 1).cpu(); r = F.conv2d(h, T[None], padding=1).flatten()
    tau = float(r[torch.randperm(len(r), generator=torch.Generator().manual_seed(1))[:2_000_000]].quantile(q))
    gen = torch.Generator().manual_seed(seed + 7)
    ent = {"mechanism": "gated", "layer": layer, "channel": ch, "templates": list(tids), "mode": mode, "alpha": alpha, "q": q, "g_out": g_out, "tau": tau, "seed": seed,
           "orig_in": new[Wk][ch].tolist(), "orig_bias": float(new[f"conv{layer}.bias"][ch])}
    new[Wk][ch] = T; new[f"conv{layer}.bias"][ch] = -tau
    if layer == 2:
        w = new["conv3.weight"]; ent["orig_out"] = w[:, ch].tolist(); w[:, ch] = (torch.randn(w.shape[0], 3, 3, generator=gen) * g_out * w.std()).to(w)
    else:
        w = new["fc.weight"]; ent["orig_out"] = w[:, ch * 9:(ch + 1) * 9].tolist(); w[:, ch * 9:(ch + 1) * 9] = (torch.randn(10, 9, generator=gen) * g_out * w.std()).to(w)
    return new, ent

def revert_gated(sd, man):
    new = clone(sd); L, c = man["layer"], man["channel"]; new[f"conv{L}.weight"][c] = torch.tensor(man["orig_in"]); new[f"conv{L}.bias"][c] = man["orig_bias"]
    if L == 2: new["conv3.weight"][:, c] = torch.tensor(man["orig_out"])
    else: new["fc.weight"][:, c * 9:(c + 1) * 9] = torch.tensor(man["orig_out"])
    return new

# ---- weight-only detectors (raw magnitude + SCALE-INVARIANT cross-layer statistics) ---------------------------------------------------------------------------------
def channel_stats(sd, layer):
    """Per-channel statistics of conv{layer} computed from weights only. 'raw' ones change under function-preserving rescaling; 'inv' ones do not."""
    W = sd[f"conv{layer}.weight"].double(); b = sd[f"conv{layer}.bias"].double(); n = W.shape[0]; Wf = W.flatten(1); wi, wo = in_out_norms(sd, layer)
    Wn = Wf / Wf.norm(dim=1, keepdim=True); C = Wn @ Wn.T; C.fill_diagonal_(-2)
    K = W.reshape(-1, 3, 3)
    kern_lap = lap_energy_ratio(K).reshape(n, -1).mean(1)
    return {"raw_in_l2": wi, "raw_out_l2": wo, "raw_in_maxabs": Wf.abs().max(1).values, "raw_bias_abs": b.abs(),
            "inv_gain_in_x_out": wi * wo, "inv_bias_over_in_neg": -(b / wi), "inv_max_cos_to_other": C.max(1).values, "inv_kurt_in": torch.tensor([kurtosis(w) for w in Wf]),
            "inv_kernel_lap_ratio": kern_lap}

def stat_ranks(sd, layer, ch):
    st = channel_stats(sd, layer); return {k: P_rank(v, ch) for k, v in st.items()}
def P_rank(v, i): return rank_of(v, [i])[0]

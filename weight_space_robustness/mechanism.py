"""Local mechanism study helpers. Transformations act on state dicts (no patch-limit validation: this is analysis, not an LLM interface).
Measurements use FRESH attacks on every model, identical attack seeds, on the validation split (test set is never touched here)."""
import copy, numpy as np, torch, torch.nn.functional as F
from .evaluate import robust_correct, clean_correct
from .patching import edit_stats
from .attacks import pgd_linf

ASTRA_CONV1 = [0, 8, 12, 13, 9, 4]       # c1 / c4 filters (order as in Astra's diagnostic)
ASTRA_FC = [21, 19, 11]                  # c4 conv3 channels whose fc columns were scaled by 0.8
POOL = 9                                 # fc features per conv3 channel (3x3 adaptive pool)

def lap_planes(W):
    """4-neighbour graph Laplacian on the last two (3x3) dims, in-kernel neighbours only (sum of output == 0 => sum-preserving)."""
    P = F.pad(W, (1, 1, 1, 1)); M = F.pad(torch.ones_like(W), (1, 1, 1, 1)); out = torch.zeros_like(W)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        out += M[..., 1 + dy:4 + dy, 1 + dx:4 + dx] * (P[..., 1 + dy:4 + dy, 1 + dx:4 + dx] - W)
    return out

def smooth(sd, layer, filters, alpha):
    new = {k: v.clone() for k, v in sd.items()}; W = new[f"{layer}.weight"]; idx = torch.tensor(list(filters), device=W.device)
    W[idx] = W[idx] + alpha * lap_planes(W[idx]); return new

def fc_atten(sd, channels, factor):
    new = {k: v.clone() for k, v in sd.items()}
    for c in channels: new["fc.weight"][:, c * POOL:(c + 1) * POOL] *= factor
    return new

def fc_prop(sd, rel, strength):
    """Per-conv3-channel fc column scaling 1 - strength * rel/max(rel)."""
    new = {k: v.clone() for k, v in sd.items()}; s = 1 - strength * rel / rel.max()
    new["fc.weight"] *= s.repeat_interleave(POOL).to(new["fc.weight"].device)[None, :]; return new

def scale_filters(sd, layer, filters, factor):
    new = {k: v.clone() for k, v in sd.items()}; new[f"{layer}.weight"][list(filters)] *= factor; return new

def shift_diagnostics(model, split, acfg, eps=0.05):
    """Re-computation of Astra's inspect_failures activation-shift diagnostic (dev data, PGD standard tier). Returns per-layer rel/abs shift, mean clean act."""
    t = acfg["tiers"]["standard"]; x, y = split.x, split.y
    xa, _ = pgd_linf(model, x, y, eps, t["steps"], t["restarts"], "ce", acfg["rel_step"], acfg["seed"])
    with torch.no_grad(): _, ac = model(x, True); _, aa = model(xa, True)
    out = {}
    for l in ac:
        d = (aa[l] - ac[l]).abs().mean((0, 2, 3)); b = ac[l].mean((0, 2, 3)) + 1e-6
        out[l] = {"rel": (d / b).cpu(), "abs": d.cpu(), "clean_act": b.cpu()}
    return out

def topk(score, k, largest=True): return score.topk(k, largest=largest).indices.tolist()

class Measurer:
    def __init__(self, orig, split, acfg, tier="standard", eps=(0.025, 0.05, 0.10), seed_shift=0):
        self.orig, self.split, self.tier, self.eps = orig, split, tier, tuple(eps)
        self.a = copy.deepcopy(acfg); self.a["seed"] = acfg["seed"] + seed_shift
        self.sd0 = {k: v.detach().clone() for k, v in orig.state_dict().items()}; self.params = {n for n, _ in orig.named_parameters()}
        self.base = self._run(self.sd0)
    def model(self, sd): m = copy.deepcopy(self.orig); m.load_state_dict(sd); return m.eval()
    def _run(self, sd):
        m = self.model(sd); x, y = self.split.x, self.split.y
        masks = {"clean": clean_correct(m, x, y).cpu().numpy()}
        for e in self.eps: masks[e] = robust_correct(m, x, y, e, self.tier, self.a).cpu().numpy()
        return masks
    def __call__(self, name, sd, **meta):
        masks = self._run(sd); st = edit_stats(self.sd0, sd, self.params); b = self.base
        r = {"name": name, "clean": float(masks["clean"].mean()), "d_clean": float(masks["clean"].mean() - b["clean"].mean()),
             "robust": {str(e): float(masks[e].mean()) for e in self.eps}, "d_robust": {str(e): float(masks[e].mean() - b[e].mean()) for e in self.eps},
             "n_changed": st["n_changed"], "l2": st["l2"], "linf": st["linf"], "rel_l2": {k: v["rel_l2"] for k, v in st["per_tensor"].items()}, **meta}
        self.last_masks = masks; return r

def paired_ci(a, b, n=2000, seed=0):
    """mean(b - a) and 95% bootstrap CI over samples (a, b boolean per-sample arrays)."""
    d = b.astype(float) - a.astype(float); rng = np.random.RandomState(seed); bs = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

def interaction_ci(base, a, b, ab, n=2000, seed=0):
    d = ab.astype(float) - a.astype(float) - b.astype(float) + base.astype(float); rng = np.random.RandomState(seed)
    bs = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(n)]; return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

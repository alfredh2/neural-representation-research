"""Safe weight-patch engine. Allowlisted ops only; every patch is validated BEFORE it touches weights; edits are applied
to a copy under torch.no_grad(). Magnitude limits are measured against the ORIGINAL checkpoint (cumulative), so chaining
many small patches cannot bypass them.

Patch = {"description": str, "ops": [op, ...]}.  Selector `index`: list with one entry per tensor dim, each entry
 "all" | int | [ints] | {"start": a, "stop": b}   (selected region = outer product of per-dim index sets).
Ops:
 assign   {op, param, index, values}        values: scalar | nested list == selected shape | flat list of that size
 add      {op, param, index, values}        same, added to current values
 scale    {op, param, index, factor}        multiply region by scalar factor
 low_rank {op, param, rows, cols, u, v, alpha?}   W2d[rows,cols] += alpha * u @ v ; W2d = weight viewed [out, in*kh*kw]
 (conv filter edit = assign/add with index [f,"all","all","all"]; head-row edit = index [class,"all"] on fc.weight)
"""
from dataclasses import dataclass, field
import copy, math
import torch

class PatchError(ValueError): pass

@dataclass
class PatchLimits:
    max_ops: int = 24
    max_values_per_op: int = 2048
    max_abs_delta: float = 0.5
    max_rel_l2_per_tensor: float = 0.5
    max_changed_fraction: float = 0.25
    scale_range: tuple = (0.0, 2.0)
    max_rank: int = 4
    @classmethod
    def from_cfg(cls, d):
        d = dict(d); d["scale_range"] = tuple(d.get("scale_range", (0.0, 2.0))); return cls(**d)

def _norm_entry(e, n, dim):
    if e == "all": return torch.arange(n)
    if isinstance(e, bool): raise PatchError(f"dim {dim}: bool not allowed")
    if isinstance(e, int): idx = [e]
    elif isinstance(e, list):
        if not all(isinstance(i, int) and not isinstance(i, bool) for i in e): raise PatchError(f"dim {dim}: index list must be ints")
        idx = e
    elif isinstance(e, dict) and set(e) <= {"start", "stop"}:
        a, b = e.get("start", 0), e.get("stop", n)
        if not (isinstance(a, int) and isinstance(b, int)): raise PatchError(f"dim {dim}: slice bounds must be ints")
        if not (0 <= a < b <= n): raise PatchError(f"dim {dim}: slice [{a},{b}) invalid for size {n}")
        idx = list(range(a, b))
    else: raise PatchError(f"dim {dim}: bad selector {e!r}")
    if not idx: raise PatchError(f"dim {dim}: empty selection")
    if any(i < 0 or i >= n for i in idx): raise PatchError(f"dim {dim}: index out of range for size {n}")
    if len(set(idx)) != len(idx): raise PatchError(f"dim {dim}: duplicate indices")
    return torch.tensor(idx, dtype=torch.long)

def resolve_index(shape, index):
    """-> (advanced-index tuple broadcasting to the region, region shape)."""
    if index is None: index = ["all"] * len(shape)
    if not isinstance(index, list) or len(index) != len(shape):
        raise PatchError(f"index must be a list with {len(shape)} entries (one per dim of shape {list(shape)})")
    ids = [_norm_entry(e, n, d) for d, (e, n) in enumerate(zip(index, shape))]
    nd = len(ids)
    adv = tuple(t.view([-1 if j == i else 1 for j in range(nd)]) for i, t in enumerate(ids))
    return adv, tuple(len(t) for t in ids)

def _to_tensor(v, what):
    try: t = torch.tensor(v, dtype=torch.float32)
    except Exception as ex: raise PatchError(f"{what}: not a numeric array ({ex})")
    if not torch.isfinite(t).all(): raise PatchError(f"{what}: NaN/inf not allowed")
    return t

def _values_for(v, shape, what, lim):
    t = _to_tensor(v, what); n = math.prod(shape)
    if n > lim.max_values_per_op: raise PatchError(f"{what}: region has {n} elements > max_values_per_op {lim.max_values_per_op}")
    if t.ndim == 0: return t.expand(shape).clone()
    if tuple(t.shape) == tuple(shape): return t
    if t.numel() == n: return t.reshape(shape)
    raise PatchError(f"{what}: shape {list(t.shape)} does not match region shape {list(shape)}")

def _check_param(name, sd, params):
    if name not in params: raise PatchError(f"unknown parameter {name!r}; valid: {sorted(params)}")
    return sd[name]

def edit_stats(orig_sd, new_sd, params=None):
    per, tot_n, tot_c, l1, l2sq, linf = {}, 0, 0, 0., 0., 0.
    for k in orig_sd:
        if params is not None and k not in params: continue
        d = (new_sd[k] - orig_sd[k]).double(); n = d.numel(); c = int((d != 0).sum())
        tot_n += n; tot_c += c
        if c:
            w = orig_sd[k].double(); l2 = d.norm().item()
            per[k] = {"n_changed": c, "frac_changed": c / n, "l1": d.abs().sum().item(), "l2": l2, "linf": d.abs().max().item(),
                      "rel_l2": l2 / max(w.norm().item(), 1e-12)}
            l1 += per[k]["l1"]; l2sq += l2 ** 2; linf = max(linf, per[k]["linf"])
    return {"n_changed": tot_c, "n_total": tot_n, "frac_changed": tot_c / max(tot_n, 1), "l1": l1, "l2": math.sqrt(l2sq),
            "linf": linf, "tensors": sorted(per), "per_tensor": per}

@torch.no_grad()
def apply_patch(patch, orig_sd, base_sd, limits, params):
    """Validate + apply to a copy of base_sd. Returns (new_sd, stats vs ORIGINAL). Raises PatchError, never partially applies."""
    if not isinstance(patch, dict) or not isinstance(patch.get("ops"), list): raise PatchError("patch must be {'ops': [...]}")
    ops = patch["ops"]
    if not ops: raise PatchError("empty patch")
    if len(ops) > limits.max_ops: raise PatchError(f"{len(ops)} ops > max_ops {limits.max_ops}")
    new = {k: v.clone() for k, v in base_sd.items()}
    for i, op in enumerate(ops):
        tag = f"op[{i}]"
        if not isinstance(op, dict): raise PatchError(f"{tag}: must be an object")
        kind = op.get("op")
        if kind not in ("assign", "add", "scale", "low_rank"): raise PatchError(f"{tag}: unknown op {kind!r} (allowed: assign, add, scale, low_rank)")
        W = _check_param(op.get("param"), new, params)
        before = W.clone(); dv = W.device
        if kind == "low_rank":
            W2 = W.view(W.shape[0], -1) if W.ndim > 1 else None
            if W2 is None: raise PatchError(f"{tag}: low_rank needs a >=2D weight")
            rows = _norm_entry(op.get("rows", "all"), W2.shape[0], "rows"); cols = _norm_entry(op.get("cols", "all"), W2.shape[1], "cols")
            u, v = _to_tensor(op.get("u"), tag + ".u"), _to_tensor(op.get("v"), tag + ".v")
            if u.ndim != 2 or v.ndim != 2 or u.shape[1] != v.shape[0]: raise PatchError(f"{tag}: u must be [rows,r], v [r,cols]")
            if u.shape[0] != len(rows) or v.shape[1] != len(cols): raise PatchError(f"{tag}: u/v do not match rows({len(rows)})/cols({len(cols)})")
            if u.shape[1] > limits.max_rank: raise PatchError(f"{tag}: rank {u.shape[1]} > max_rank {limits.max_rank}")
            if u.numel() + v.numel() > limits.max_values_per_op: raise PatchError(f"{tag}: factors too large")
            alpha = float(op.get("alpha", 1.0))
            if not math.isfinite(alpha): raise PatchError(f"{tag}: alpha not finite")
            W2[rows.to(dv)[:, None], cols.to(dv)[None, :]] += alpha * (u.to(dv) @ v.to(dv))
        else:
            adv, shape = resolve_index(tuple(W.shape), op.get("index")); adv = tuple(t.to(dv) for t in adv)
            if kind == "scale":
                f = op.get("factor")
                if not isinstance(f, (int, float)) or isinstance(f, bool) or not math.isfinite(f): raise PatchError(f"{tag}: factor must be a finite number")
                if not (limits.scale_range[0] <= f <= limits.scale_range[1]): raise PatchError(f"{tag}: factor {f} outside {limits.scale_range}")
                W[adv] = W[adv] * f
            else:
                vals = _values_for(op.get("values"), shape, tag + ".values", limits).to(dv)
                W[adv] = vals if kind == "assign" else W[adv] + vals
        if not torch.isfinite(W).all(): raise PatchError(f"{tag}: produced non-finite weights")
        d = (W - before).abs().max().item()
        if d > limits.max_abs_delta: raise PatchError(f"{tag}: max |delta| {d:.4f} > max_abs_delta {limits.max_abs_delta}")
    st = edit_stats(orig_sd, new, params)
    if st["n_changed"] == 0: raise PatchError("patch changes no parameters relative to the original")
    if st["frac_changed"] > limits.max_changed_fraction: raise PatchError(f"changed fraction {st['frac_changed']:.3f} > {limits.max_changed_fraction}")
    for k, t in st["per_tensor"].items():
        if t["rel_l2"] > limits.max_rel_l2_per_tensor: raise PatchError(f"{k}: relative L2 change {t['rel_l2']:.3f} > {limits.max_rel_l2_per_tensor}")
    return new, st

@torch.no_grad()
def check_limits(new, base_sd, orig_sd, limits, params):
    """Same safety limits as apply_patch, for edits whose new weights were computed LOCALLY (symbolic transforms). Returns stats vs ORIGINAL."""
    for k in params:
        d = (new[k] - base_sd[k]).abs().max().item()
        if d > limits.max_abs_delta: raise PatchError(f"{k}: max |delta| {d:.4f} > max_abs_delta {limits.max_abs_delta}")
        if not torch.isfinite(new[k]).all(): raise PatchError(f"{k}: produced non-finite weights")
    st = edit_stats(orig_sd, new, params)
    if st["n_changed"] == 0: raise PatchError("patch changes no parameters relative to the original")
    if st["frac_changed"] > limits.max_changed_fraction: raise PatchError(f"changed fraction {st['frac_changed']:.3f} > {limits.max_changed_fraction}")
    for k, t in st["per_tensor"].items():
        if t["rel_l2"] > limits.max_rel_l2_per_tensor: raise PatchError(f"{k}: relative L2 change {t['rel_l2']:.3f} > {limits.max_rel_l2_per_tensor}")
    return st

@dataclass
class Candidate:
    cid: str; sd: dict; parent: str; patch: dict | None; stats: dict | None; evals: list = field(default_factory=list)

class CandidateStore:
    """Holds original + every proposed candidate (full state dicts) -> rollback to any of them."""
    def __init__(self, model, limits):
        self.model, self.limits = model, limits
        self.params = {n for n, _ in model.named_parameters()}
        orig = {k: v.detach().clone() for k, v in model.state_dict().items()}
        self.orig_sd = orig
        self.cands = {"orig": Candidate("orig", orig, "", None, None)}
        self.current, self._n = "orig", 0
    def propose(self, patch, base=None):
        base = base or self.current
        if base not in self.cands: raise PatchError(f"unknown base candidate {base!r}; have {list(self.cands)}")
        sd, st = apply_patch(patch, self.orig_sd, self.cands[base].sd, self.limits, self.params)
        self._n += 1; cid = f"c{self._n}"
        self.cands[cid] = Candidate(cid, sd, base, copy.deepcopy(patch), st); self.current = cid
        return self.cands[cid]
    def propose_sd(self, new_sd, record, base=None):
        """Register a candidate whose weights were computed locally (symbolic transform); same limits as numeric patches."""
        base = base or self.current
        if base not in self.cands: raise PatchError(f"unknown base candidate {base!r}; have {list(self.cands)}")
        st = check_limits(new_sd, self.cands[base].sd, self.orig_sd, self.limits, self.params)
        self._n += 1; cid = f"c{self._n}"
        self.cands[cid] = Candidate(cid, new_sd, base, copy.deepcopy(record), st); self.current = cid
        return self.cands[cid]
    def rollback(self, cid):
        if cid not in self.cands: raise PatchError(f"unknown candidate {cid!r}")
        self.current = cid; return self.cands[cid]
    def model_for(self, cid):
        m = copy.deepcopy(self.model); m.load_state_dict(self.cands[cid].sd); return m.eval()

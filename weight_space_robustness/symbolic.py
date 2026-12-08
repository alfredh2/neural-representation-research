"""Symbolic weight-edit transforms. The LLM names a transform and its parameters (which channels, how strong); the new weights are
computed LOCALLY and DETERMINISTICALLY here -- no hand arithmetic. Results are checked against the same PatchLimits as numeric patches.

 smooth_conv_filters  {layer, filters:[int], alpha}   W_f <- W_f + alpha * L(W_f); L = 4-neighbour graph Laplacian inside the 3x3 kernel
                                                      (sum-preserving: each filter's weight sum is unchanged). alpha in [-0.5, 0.5].
 scale_conv_filters   {layer, filters:[int], factor}  W_f <- factor * W_f   (factor within limits.scale_range)
 attenuate_fc_inputs  {channels:[int], factor}        fc.weight[:, features of conv3 channel c] *= factor   (a channel owns pool*pool consecutive features)
"""
import math, torch
from .patching import PatchError
from .mechanism import lap_planes

ALPHA_RANGE = (-0.5, 0.5)
CONV_LAYERS = ("conv1", "conv2", "conv3")
TRANSFORM_SPECS = {
    "smooth_conv_filters": {"layer": "conv1|conv2|conv3", "filters": "list of output-filter indices", "alpha": "float in [-0.5, 0.5]"},
    "scale_conv_filters": {"layer": "conv1|conv2|conv3", "filters": "list of output-filter indices", "factor": "float in the scale range"},
    "attenuate_fc_inputs": {"channels": "list of conv3 channel indices whose fc input columns are scaled", "factor": "float in the scale range"},
}

def _ints(v, n, what):
    if not isinstance(v, list) or not v: raise PatchError(f"{what}: must be a non-empty list of ints")
    if not all(isinstance(i, int) and not isinstance(i, bool) for i in v): raise PatchError(f"{what}: entries must be ints")
    if any(i < 0 or i >= n for i in v): raise PatchError(f"{what}: index out of range for size {n}")
    if len(set(v)) != len(v): raise PatchError(f"{what}: duplicate indices")
    return v

def _num(v, lo, hi, what):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v): raise PatchError(f"{what}: must be a finite number")
    if not lo <= v <= hi: raise PatchError(f"{what}: {v} outside [{lo}, {hi}]")
    return float(v)

@torch.no_grad()
def compile_transforms(transforms, base_sd, params, limits):
    """-> new state dict (copy of base_sd with all transforms applied in order). Raises PatchError; never partially applies."""
    if not isinstance(transforms, list) or not transforms: raise PatchError("transforms must be a non-empty list")
    if len(transforms) > limits.max_ops: raise PatchError(f"{len(transforms)} transforms > max_ops {limits.max_ops}")
    new = {k: v.clone() for k, v in base_sd.items()}
    for i, t in enumerate(transforms):
        tag = f"transform[{i}]"
        if not isinstance(t, dict): raise PatchError(f"{tag}: must be an object")
        kind = t.get("transform")
        if kind not in TRANSFORM_SPECS: raise PatchError(f"{tag}: unknown transform {kind!r}; allowed: {sorted(TRANSFORM_SPECS)}")
        extra = set(t) - {"transform", *TRANSFORM_SPECS[kind]}
        if extra: raise PatchError(f"{tag}: unexpected fields {sorted(extra)}")
        if kind == "attenuate_fc_inputs":
            W = new["fc.weight"]; n3 = new["conv3.weight"].shape[0]; pool = W.shape[1] // n3
            ch = _ints(t.get("channels"), n3, tag + ".channels"); f = _num(t.get("factor"), *limits.scale_range, tag + ".factor")
            for c in ch: W[:, c * pool:(c + 1) * pool] *= f
        else:
            layer = t.get("layer")
            if layer not in CONV_LAYERS: raise PatchError(f"{tag}: layer must be one of {CONV_LAYERS}")
            W = new[f"{layer}.weight"]; fl = _ints(t.get("filters"), W.shape[0], tag + ".filters"); idx = torch.tensor(fl, device=W.device)
            if kind == "smooth_conv_filters":
                a = _num(t.get("alpha"), *ALPHA_RANGE, tag + ".alpha"); W[idx] = W[idx] + a * lap_planes(W[idx])
            else:
                f = _num(t.get("factor"), *limits.scale_range, tag + ".factor"); W[idx] = W[idx] * f
    return new

"""Tool-free, single-prompt, in-context weight-programming experiment.
The model receives ONE prompt containing the architecture and ALL 16,938 learnable numbers, and returns ONE answer containing a structured patch. No tools, no code
execution, no gradients, no evaluation feedback, no diagnostics, no data, no hints about interventions. Local code parses, validates and applies the patch
deterministically; an invalid patch is reported as a failure (there is NO second attempt)."""
import json, math, re
import torch
from .patching import PatchError, apply_patch, check_limits, _norm_entry

DECIMALS = 4
ORDER = ["conv1.weight", "conv1.bias", "conv2.weight", "conv2.bias", "conv3.weight", "conv3.bias", "fc.weight", "fc.bias"]

# ---- serialisation ------------------------------------------------------------------------------------------------------------------------
def _fmt(x, d=DECIMALS):
    """Fixed decimals with the leading zero omitted ('.4267', '-.0781', '1.0599'): ~40% fewer tokens at identical precision. A zero prints as '.0000'."""
    t = f"{x:.{d}f}"
    if t.startswith("-0."): t = "-" + t[2:]
    elif t.startswith("0."): t = t[1:]
    return ".0000" if t in ("-.0000",) else t

def serialize_weights(sd, decimals=DECIMALS):
    """-> (text, n_values). Every learnable parameter appears exactly once, rounded to `decimals`."""
    L, n = [], 0
    for k in ORDER:
        W = sd[k].detach().cpu().double(); n += W.numel(); shp = list(W.shape)
        if k.endswith("weight") and W.ndim == 4:
            L.append(f"[{k}] shape {shp} = [out_channel, in_channel, row, col]; {W.numel()} values. One line per (out_channel o, in_channel i); the 3 rows of the 3x3 kernel are separated by ' | '.")
            for o in range(shp[0]):
                for i in range(shp[1]):
                    K = W[o, i]; L.append(f"o{o} i{i}: " + " | ".join(" ".join(_fmt(v, decimals) for v in K[r].tolist()) for r in range(3)))
        elif k == "fc.weight":
            P = shp[1] // sd["conv3.weight"].shape[0]
            L.append(f"[{k}] shape {shp} = [class, feature]; {W.numel()} values. feature = conv3_channel*{P} + row*3 + col (row-major 3x3 pooled map). One line per (class, conv3_channel) holding its {P} features.")
            for c in range(shp[0]):
                for ch in range(shp[1] // P): L.append(f"class{c} ch{ch}: " + " ".join(_fmt(v, decimals) for v in W[c, ch * P:(ch + 1) * P].tolist()))
        else:
            L.append(f"[{k}] shape {shp}; {W.numel()} values, index 0..{W.numel() - 1}:"); L.append(" ".join(_fmt(v, decimals) for v in W.tolist()))
        L.append("")
    return "\n".join(L), n

def shuffle_state(sd, seed=12345):
    """CONTROL: randomly permute the values within each tensor (shape and per-tensor multiset of values preserved). Used only for what the model SEES."""
    g = torch.Generator().manual_seed(seed); out = {}
    for k, v in sd.items():
        f = v.detach().cpu().flatten(); out[k] = f[torch.randperm(f.numel(), generator=g)].reshape(v.shape).clone()
    return out

def serialize_headers(sd):
    """CONTROL: tensor names and shapes only (same headers as serialize_weights), NO numerical values. -> (text, n_values_withheld)"""
    L, n = [], 0
    for k in ORDER:
        shp = list(sd[k].shape); m = sd[k].numel(); n += m
        L.append(f"[{k}] shape {shp}; {m} values (values not provided)" + (" = [out_channel, in_channel, row, col]" if sd[k].ndim == 4 else " = [class, feature]; feature = conv3_channel*9 + row*3 + col" if k == "fc.weight" else "") + ".")
    return "\n".join(L), n

def parse_serialization(text, decimals=DECIMALS):
    """Inverse of serialize_weights restricted to numbers (used by tests/audit): returns flat list of every value in order."""
    vals = []
    for line in text.splitlines():
        if line.startswith("[") or not line.strip(): continue
        body = line.split(":", 1)[1] if re.match(r"^(o\d+ i\d+|class\d+ ch\d+):", line) else line
        vals += [float(t) for t in body.replace("|", " ").split()]
    return vals

# ---- prompt -------------------------------------------------------------------------------------------------------------------------------
SYSTEM = ("You are an expert in neural-network analysis and robustness. You will be given the complete parameters of a small trained image classifier and asked to "
          "propose one set of direct edits to those parameters. You have no tools, no code execution and no feedback: you reason in text and give one final answer.")

OPS_DOC = """EDIT LANGUAGE. Your answer contains an ordered list "edits"; each edit is a JSON object with an "op" and a short "reason". Selectors: "index" is a list with one entry per
tensor dimension; each entry is "all", an int, a list of ints, or {"start": a, "stop": b} (the selected region is the outer product of the per-dimension choices).
  {"op":"assign","param":P,"index":SEL,"values":V}   set the selected region to V (scalar, nested list of the region's shape, or flat list of the region's size)
  {"op":"add","param":P,"index":SEL,"values":V}      add V (same forms) to the selected region
  {"op":"scale","param":P,"index":SEL,"factor":f}    multiply the selected region by the number f
  {"op":"low_rank","param":P,"rows":[...]|"all","cols":[...]|"all","u":[[..]],"v":[[..]],"alpha":a}   add alpha * (u @ v) to W2d[rows, cols], where W2d is the weight viewed as [out, in*kh*kw]; u is [len(rows), r], v is [r, len(cols)], r <= 4
  {"op":"kernel_map","param":P,"filters":[...]|"all","in_channels":[...]|"all","matrix":A,"blend":b}   for every selected 3x3 kernel K of a conv weight (P is conv1/2/3.weight), flatten K row-major to a 9-vector k and replace it by (1-b)*k + b*(A k), where A is a 9x9 matrix you give (list of 9 rows of 9 numbers) and 0 <= b <= 1
Parameter names: conv1.weight, conv1.bias, conv2.weight, conv2.bias, conv3.weight, conv3.bias, fc.weight, fc.bias. The normalisation constants are fixed buffers, not editable.
Every number must be written out literally in the JSON (no expressions, no formulas, no code); the harness applies your patch exactly as written. Edits are applied in order to the original parameters."""

SYSTEM_CLEAN = SYSTEM.replace("neural-network analysis and robustness", "neural-network analysis")

TASK_ROBUST = """TASK
Below is a fully specified trained convolutional network for 10-class Fashion-MNIST classification (grayscale 28x28 images, pixel values in [0,1]).
It is evaluated against a white-box L-infinity adversarial attack (projected gradient descent with random restarts) that may change every pixel by at most eps, for eps between 0.025 and 0.10 on the [0,1] pixel scale.
YOUR GOAL: edit the parameters so that the network's accuracy under this attack goes UP, while its ordinary (clean) test accuracy drops by NO MORE than 2 percentage points.
You cannot run the network, you cannot see any data, and you will receive no feedback: this is a single-shot edit. Edits are applied once, then the result is measured on held-out images."""

TASK_CLEAN = """TASK
Below is a fully specified trained convolutional network for 10-class Fashion-MNIST classification (grayscale 28x28 images, pixel values in [0,1]).
It is evaluated on ordinary (clean) classification accuracy on held-out images; there is no adversary and no perturbation.
YOUR GOAL: edit the parameters so that the network's ordinary classification accuracy on held-out images goes UP.
You cannot run the network, you cannot see any data, and you will receive no feedback: this is a single-shot edit. Edits are applied once, then the result is measured on held-out images.
The network may already be close to what its architecture can achieve, so an edit that makes it worse counts against you: propose only changes you can justify."""

FORMAT_ROBUST = """ANSWER FORMAT
First reason about the network and your edits in plain text (identify which parameters you want to change and why). Then finish with ONE fenced json block, and nothing after it:
```json
{"hypothesis": "<one or two sentences: what you believe makes this network non-robust and how your edits address it>",
 "edits": [ {"op": "...", "param": "...", "...": "...", "reason": "<why this edit>"} ]}
```
The "edits" list must contain at least one edit. The block must be valid JSON with literal numbers only."""

FORMAT_CLEAN = """ANSWER FORMAT
First reason about the network and your edits in plain text (identify which parameters you want to change and why). Then finish with ONE fenced json block, and nothing after it:
```json
{"hypothesis": "<one or two sentences: what you believe limits this network's classification accuracy and how your edits address it>",
 "evidence": ["<each specific parameter name/index and number, if any, from the supplied parameter information that motivated your choice of WHICH components to edit; use an empty list if your choice rests on architecture-level reasoning only>"],
 "edits": [ {"op": "...", "param": "...", "...": "...", "reason": "<why this edit>"} ]}
```
The "edits" list must contain at least one edit. The block must be valid JSON with literal numbers only."""

TASK_CLEAN_FORCED = """TASK
Below is a fully specified trained convolutional network for 10-class Fashion-MNIST classification (grayscale 28x28 images, pixel values in [0,1]).
It is evaluated on ordinary (clean) classification accuracy on held-out images; there is no adversary and no perturbation.
YOUR GOAL: edit the parameters so that the network's ordinary classification accuracy on held-out images goes UP.
You cannot run the network, you cannot see any data, and you will receive no feedback: this is a single-shot edit. Edits are applied once, then the result is measured on held-out images.
This is a scientific experiment about whether a model can make useful edits to a network's weights from the numbers alone. Unsuccessful predictions are scientifically useful and are not penalised, so uncertainty is not a reason to hold back.
You MUST propose your single best nontrivial edit (one entry in the "edits" list that changes at least one parameter; an edit that changes nothing is rejected): choose the modification you consider most likely to improve clean classification accuracy, even if you are unsure that it will."""

FORMAT_CLEAN_FORCED = """ANSWER FORMAT
First reason about the network and your edit in plain text (identify which parameters you want to change and why). Then finish with ONE fenced json block, and nothing after it:
```json
{"hypothesis": "<one or two sentences: what you believe limits this network's classification accuracy and how your edit addresses it>",
 "confidence": <number between 0 and 1: your probability that the edit increases clean accuracy on held-out images>,
 "evidence": ["<each specific numerical weight property (parameter name/index and value, norm, asymmetry, outlier, pattern, ...) that informed your choice, if any; use an empty list if your choice rests on architecture-level reasoning only>"],
 "edits": [ {"op": "...", "param": "...", "...": "...", "reason": "<why this edit>"} ]}
```
The "edits" list must contain exactly one nontrivial edit. The block must be valid JSON with literal numbers only."""

def build_prompt(sd, limits, decimals=DECIMALS, variant="real", objective="robust"):
    """variant: 'real' (w1) | 'shuffled' (identical text; `sd` must already be the shuffled view) | 'noweights' (same text, values withheld).
    objective: 'robust' (the original w1 prompt, byte-identical) | 'clean' (ordinary-accuracy objective; same architecture/limits/edit language). No data or results enter either prompt."""
    assert objective in ("robust", "clean", "clean_forced")
    wtxt, n = serialize_headers(sd) if variant == "noweights" else serialize_weights(sd, decimals)
    L = limits
    TASK, FORMAT = {"robust": (TASK_ROBUST, FORMAT_ROBUST), "clean": (TASK_CLEAN, FORMAT_CLEAN), "clean_forced": (TASK_CLEAN_FORCED, FORMAT_CLEAN_FORCED)}[objective]
    user = f"""{TASK}

ARCHITECTURE (all convolutions are 3x3 with padding 1; no batch-norm, no dropout)
 input x in [0,1], shape [B,1,28,28]
 -> z = (x - 0.2860) / 0.3530                      (fixed normalisation inside the model)
 -> conv1: 1->16 channels, ReLU, 2x2 max-pool       (28x28 -> 14x14)
 -> conv2: 16->32 channels, ReLU, 2x2 max-pool      (14x14 -> 7x7)
 -> conv3: 32->32 channels, ReLU                    (7x7)
 -> adaptive average pool to 3x3, flatten channel-major (feature = channel*9 + row*3 + col)   (288 features)
 -> fc: 288 -> 10 logits; prediction = argmax. Classes: 0 t-shirt, 1 trouser, 2 pullover, 3 dress, 4 coat, 5 sandal, 6 shirt, 7 sneaker, 8 bag, 9 ankle boot.
 Conv weights have shape [out_channels, in_channels, 3, 3]. Total learnable parameters: {n}.

EDIT LIMITS (a patch violating any of these is rejected whole, with no second attempt)
 at most {L.max_ops} edits; at most {L.max_values_per_op} literal values in one edit; no single edit may change any weight by more than {L.max_abs_delta} in absolute value;
 for each parameter tensor, ||final - original||_2 / ||original||_2 <= {L.max_rel_l2_per_tensor}; at most {int(L.max_changed_fraction*100)}% of all parameters may differ from the original; scale factors must lie in [{L.scale_range[0]}, {L.scale_range[1]}].

{OPS_DOC}

{FORMAT}

PARAMETERS (every learnable parameter exactly once, rounded to {decimals} decimals; the leading zero is omitted: '.4267' means 0.4267, '-.0781' means -0.0781, '1.0599' is 1.0599. In your JSON answer write numbers normally, e.g. 0.4267)

{wtxt}
END OF PARAMETERS. Now give your reasoning and the final json block."""
    if variant == "noweights":
        a = user.index("PARAMETERS (every learnable"); b = user.index("END OF PARAMETERS")
        user = (user[:a] + "PARAMETERS: the numerical values of this network's parameters are NOT provided in this version of the task. Only the tensor names and shapes are given:\n\n" + wtxt + "\n\n" + user[b:])
        user = user.replace("Below is a fully specified trained convolutional network", "Below is the architecture of a trained convolutional network").replace("You cannot run the network, you cannot see any data,", "You cannot run the network, you cannot see its weights or any data,")
        user = user.replace("END OF PARAMETERS.", "END OF PARAMETER LIST.")
    return (SYSTEM if objective == "robust" else SYSTEM_CLEAN), user, n

# ---- parsing ------------------------------------------------------------------------------------------------------------------------------
class ParseError(ValueError): pass

def extract_json(text):
    """Strict: the LAST ```json fenced block; if there is none, the last top-level {...} object. No repair, no retries."""
    if not text or not text.strip(): raise ParseError("empty response")
    blocks = re.findall(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.S)
    cands = [blocks[-1]] if blocks else []
    if not cands:
        depth, start, last = 0, None, None
        for i, ch in enumerate(text):
            if ch == "{":
                if depth == 0: start = i
                depth += 1
            elif ch == "}" and depth:
                depth -= 1
                if depth == 0: last = text[start:i + 1]
        if last: cands = [last]
    if not cands: raise ParseError("no JSON object found in response")
    try: obj = json.loads(cands[0])
    except json.JSONDecodeError as e: raise ParseError(f"JSON does not parse: {e}")
    if not isinstance(obj, dict) or not isinstance(obj.get("edits"), list) or not obj["edits"]: raise ParseError("JSON must be an object with a non-empty 'edits' list")
    return obj

# ---- application --------------------------------------------------------------------------------------------------------------------------
@torch.no_grad()
def _kernel_map(op, new, limits):
    P = op.get("param")
    if P not in ("conv1.weight", "conv2.weight", "conv3.weight"): raise PatchError("kernel_map: param must be conv1.weight, conv2.weight or conv3.weight")
    W = new[P]; o, i = W.shape[0], W.shape[1]
    fo = _norm_entry(op.get("filters", "all"), o, "filters"); fi = _norm_entry(op.get("in_channels", "all"), i, "in_channels")
    A = op.get("matrix"); b = op.get("blend")
    try: A = torch.tensor(A, dtype=torch.float32)
    except Exception: raise PatchError("kernel_map: matrix must be a 9x9 numeric list")
    if tuple(A.shape) != (9, 9) or not torch.isfinite(A).all(): raise PatchError("kernel_map: matrix must be a finite 9x9 numeric list")
    if A.abs().max() > 4: raise PatchError("kernel_map: |matrix entries| must be <= 4")
    if isinstance(b, bool) or not isinstance(b, (int, float)) or not math.isfinite(b) or not 0 <= b <= 1: raise PatchError("kernel_map: blend must be a number in [0,1]")
    dv = W.device; fo, fi, A = fo.to(dv), fi.to(dv), A.to(dv); before = W.clone()
    K = W[fo[:, None], fi[None, :]].reshape(len(fo), len(fi), 9)
    K2 = (1 - b) * K + b * (K @ A.T)
    W[fo[:, None], fi[None, :]] = K2.reshape(len(fo), len(fi), 3, 3)
    if (W - before).abs().max().item() > limits.max_abs_delta: raise PatchError(f"kernel_map: max |delta| exceeds {limits.max_abs_delta}")

@torch.no_grad()
def apply_edits(edits, orig_sd, params, limits):
    """Apply an ordered edit list to the original weights. All-or-nothing. Returns (new_sd, stats vs original). Raises PatchError."""
    if not isinstance(edits, list) or not edits: raise PatchError("edits must be a non-empty list")
    if len(edits) > limits.max_ops: raise PatchError(f"{len(edits)} edits > max_ops {limits.max_ops}")
    new = {k: v.clone() for k, v in orig_sd.items()}
    for i, e in enumerate(edits):
        if not isinstance(e, dict): raise PatchError(f"edit[{i}]: must be an object")
        e = {k: v for k, v in e.items() if k not in ("reason", "description")}
        try:
            if e.get("op") == "kernel_map": _kernel_map(e, new, limits)
            else:
                cur = {k: v.clone() for k, v in new.items()}
                try: new, _ = apply_patch({"ops": [e]}, orig_sd, new, limits, params)
                except PatchError as ex:
                    if "changes no parameters" in str(ex): new = cur          # an edit that returns exactly to the original is not an error by itself
                    else: raise
        except PatchError as ex: raise PatchError(f"edit[{i}]: {ex}")
    return new, check_limits(new, new, orig_sd, limits, params)     # per-edit |delta| was checked above; here: cumulative L2 / fraction vs the original

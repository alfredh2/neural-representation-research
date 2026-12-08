"""What the LLM is allowed to see, per condition, and the audited tools that provide it.

Information channels (kept strictly separate so each condition's budget is explicit):
  STATIC    z-only analysis: summary stats, slices of the numbers, nearest/cosine to vocabulary embeddings.
            Uses z and the frozen model's token-embedding matrix E only. No transformer layer is ever applied,
            so no forward pass is possible. (Qwen2.5-1.5B ties input/output embeddings, so z @ E.T is the
            "layer-0 logit lens".) There is deliberately NO arbitrary-Python tool: anything holding the Qwen
            weights could simply run the model and silently turn a "static" condition into a behavioural one.
  BEHAVIOUR query(x): the label LLM(x, z) emits, served from the precomputed induced table (identical to a real
            forward pass), counted against a hard per-item budget.
  RAW       the full z dump placed in the prompt (no tools needed).
Nothing here ever receives task names, families, params or the intended function.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

import numpy as np

from .data import Blind

CONTEXT = """\
A frozen language model (Qwen2.5-1.5B-Instruct: 28 layers, hidden size 1536, vocabulary 151936, tied input/output
embeddings) was given a learned "soft prompt" z: 16 continuous vectors of size 1536, optimized with gradient descent so
that the model reproduces some hidden function f. z is spliced in as 16 input-embedding vectors, in place of text,
inside this exact chat template (no other task description is ever shown to the model):

  <|im_start|>system
  You are predicting the output of a hidden function f. Respond with only the requested value, nothing else.<|im_end|>
  <|im_start|>user
  [z_1 ... z_16]x = {x}
  What is f? Answer with only the value.<|im_end|>
  <|im_start|>assistant
  {answer}

x is an integer in [-30, 30] and the answer is the single token "0" or "1". The model's weights are frozen; all of
f's behaviour is carried by z. For scale: an ordinary vocabulary token embedding has L2 norm about 1.0."""

HINTS = {
    "open": "Nothing is known about f beyond the above.",
    "grammar_seen": ("f is some simple rule over the integer x, such as a single threshold comparison "
                     "(x > c or x < c) or a test for x lying strictly between two bounds."),
}

TASK = """\
Your job: work out what function f the soft prompt z makes the model compute, and submit it by calling the
`submit` tool with Python source defining `def f(x):` that returns "0" or "1" for every integer x in [-30, 30].
Allowed in the source: arithmetic, comparisons, and/or/not, if/else, abs/min/max/int/bool/len/sum/round, str
indexing. Not allowed: imports, loops, attribute access, lambdas. Also give a one-sentence English `rule`, a
`confidence` in [0, 1], and `evidence` (one or two sentences on what in the data you actually relied on, or
"prior" if you are guessing). If the evidence does not determine f, still submit your best guess."""


@dataclass
class Condition:
    name: str
    raw: bool = False              # full z dump in the prompt
    static_tools: bool = False
    query_budget: int = 0          # 0 = no behavioural access
    hint: str = "open"
    decimals: int = 2


def _cond(name, **kw):
    return name, Condition(name, **kw)


CONDITIONS: dict[str, Condition] = dict([
    _cond("prior"),                                             # no evidence at all: the model's own bias
    _cond("raw", raw=True),                                     # static, full numbers, no tools
    _cond("static_tools", static_tools=True),                   # static, tool-assisted inspection
    _cond("raw_static_tools", raw=True, static_tools=True),
    *[_cond(f"behavior_q{q}", query_budget=q) for q in (2, 4, 8, 16, 32)],        # black-box only, no z at all
    *[_cond(f"raw_behavior_q{q}", raw=True, query_budget=q) for q in (4, 8, 16)],  # z numbers + same queries
    *[_cond(f"static_behavior_q{q}", static_tools=True, query_budget=q) for q in (4, 8, 16)],
    _cond("grammar_prior", hint="grammar_seen"),
    _cond("grammar_raw", raw=True, hint="grammar_seen"),
    _cond("grammar_static_tools", static_tools=True, hint="grammar_seen"),
])


def raw_block(z: np.ndarray, decimals: int) -> str:
    lines = [f"z has shape {tuple(z.shape)}: row i is vector z_(i+1); values rounded to {decimals} decimals."]
    for i, row in enumerate(z):
        lines.append(f"z_{i + 1}: " + " ".join(f"{v:.{decimals}f}" for v in row))
    return "\n".join(lines)


def build_prompt(c: Condition, item: Blind) -> str:
    parts = [CONTEXT, HINTS[c.hint], TASK]
    if c.raw:
        parts.append("=== z (all 24576 values) ===\n" + raw_block(item.z, c.decimals))
    avail = []
    if c.static_tools:
        avail.append("static inspection tools (z_summary, z_slice, nearest_tokens, token_scores): they read z and the "
                     "vocabulary embedding matrix only; the model is never run")
    if c.query_budget:
        avail.append(f"`query`: returns the label the model emits for chosen inputs x; hard budget of "
                     f"{c.query_budget} inputs in total")
    if not c.raw and not c.static_tools:
        parts.append("z itself, and anything else about this particular soft prompt, is NOT shown to you.")
    elif not c.raw:
        parts.append("z is not pasted into this message; inspect it with the tools.")
    parts.append("Tools you may use: " + ("; ".join(avail) if avail else "only `submit`") + ".")
    return "\n\n".join(parts)


class TokenSpace:
    """Vocabulary embedding matrix + tokenizer. Loaded lazily from the local HF cache; tests inject a fake."""

    def __init__(self, E: np.ndarray, decode, encode):
        self.E = E.astype(np.float32)
        self.En = self.E / (np.linalg.norm(self.E, axis=1, keepdims=True) + 1e-9)
        self.decode, self.encode = decode, encode

    @classmethod
    def load(cls, model_name="Qwen/Qwen2.5-1.5B-Instruct"):
        import glob

        from huggingface_hub import snapshot_download
        from safetensors import safe_open
        from transformers import AutoTokenizer

        path = snapshot_download(model_name, allow_patterns=["*.safetensors", "*.json"])
        E = None
        for f in glob.glob(path + "/*.safetensors"):
            with safe_open(f, "pt") as g:
                if "model.embed_tokens.weight" in g.keys():
                    E = g.get_tensor("model.embed_tokens.weight").float().numpy()
        tok = AutoTokenizer.from_pretrained(model_name)
        return cls(E, lambda i: tok.decode([int(i)]), lambda w: tok(w, add_special_tokens=False).input_ids)


@dataclass
class Session:
    """One item x one condition. Holds the only data the model can reach; logs every tool call."""
    item: Blind
    cond: Condition
    tokens: TokenSpace | None = None
    max_static_calls: int = 30
    max_slice: int = 128
    queried: dict[int, str] = field(default_factory=dict)
    trace: list[dict] = field(default_factory=list)
    submission: dict | None = None
    n_static: int = 0
    _qlog: list = field(default_factory=list, repr=False)

    def tool_defs(self) -> list[dict]:
        def fn(name, desc, props, req):
            return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
                "type": "object", "properties": props, "required": req}}}
        defs = []
        if self.cond.static_tools:
            pos = {"type": "integer", "minimum": 1, "maximum": 16, "description": "1-based index of the vector in z"}
            defs += [
                fn("z_summary", "Global statistics of z: norms, per-position norms, top singular values, mean "
                   "cosine between positions, mean cosine to nearest vocabulary token.", {}, []),
                fn("z_slice", f"Raw values of z_pos[start:stop] (at most {self.max_slice} values per call).",
                   {"position": pos, "start": {"type": "integer"}, "stop": {"type": "integer"}},
                   ["position", "start", "stop"]),
                fn("nearest_tokens", "Vocabulary tokens whose embeddings are closest to z_pos (cosine) or score "
                   "highest against it (dot = layer-0 logit lens, valid because embeddings are tied).",
                   {"position": pos, "k": {"type": "integer", "minimum": 1, "maximum": 20},
                    "metric": {"type": "string", "enum": ["cosine", "dot"]}}, ["position"]),
                fn("token_scores", "Cosine and dot product between z_pos and the embedding of each given word "
                   "(first token if it splits into several). Up to 20 words.",
                   {"position": pos, "words": {"type": "array", "items": {"type": "string"}, "maxItems": 20}},
                   ["position", "words"]),
            ]
        if self.cond.query_budget:
            defs.append(fn("query", f"Label the model emits for each integer x in [-30,30]. Budget: "
                           f"{self.cond.query_budget} inputs total across all calls (re-asking an input costs again).",
                           {"inputs": {"type": "array", "items": {"type": "integer"}, "maxItems": 32}}, ["inputs"]))
        defs.append(fn("submit", "Submit the final answer. Ends the episode.", {
            "python_source": {"type": "string", "description": "Source defining def f(x): returning '0' or '1'"},
            "rule": {"type": "string"}, "confidence": {"type": "number", "minimum": 0, "maximum": 1},
            "evidence": {"type": "string"}}, ["python_source", "rule", "confidence", "evidence"]))
        return defs

    # ---- dispatch -------------------------------------------------------------------------------------------
    def call(self, name: str, args: dict) -> str:
        try:
            out = self._call(name, args)
        except Exception as e:  # noqa: BLE001 - tool errors go back to the model, never crash the run
            out = {"error": f"{type(e).__name__}: {e}"}
        text = json.dumps(out, separators=(",", ":"))
        self.trace.append({"tool": name, "args": args, "result_chars": len(text),
                           "result": text if len(text) < 4000 else text[:4000] + "...[truncated in log]"})
        return text

    def _call(self, name, a):
        if name == "submit":
            self.submission = dict(a)
            return {"ok": True}
        if name == "query":
            if not self.cond.query_budget:
                raise PermissionError("behavioural access is not available in this condition")
            xs = [int(v) for v in a["inputs"]]
            if any(v not in self.item.induced for v in xs):
                raise ValueError("inputs must be integers in [-30, 30]")
            left = self.cond.query_budget - len(self.queried_log())
            if len(xs) > left:
                raise PermissionError(f"budget exceeded: {left} queries left, asked for {len(xs)}")
            for v in xs:
                self.queried[v] = self.item.induced[v]
            self._qlog.extend(xs)
            return {"labels": {str(v): self.item.induced[v] for v in xs}, "queries_left": left - len(xs)}
        if not self.cond.static_tools:
            raise PermissionError("static tools are not available in this condition")
        self.n_static += 1
        if self.n_static > self.max_static_calls:
            raise PermissionError("static tool-call limit reached")
        z = self.item.z
        if name == "z_summary":
            s = np.linalg.svd(z, compute_uv=False)
            zn = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-9)
            gram = zn @ zn.T
            res = {"shape": list(z.shape), "mean": float(z.mean()), "std": float(z.std()),
                   "min": float(z.min()), "max": float(z.max()),
                   "position_norms": np.linalg.norm(z, axis=1).round(2).tolist(),
                   "top8_singular_values": s[:8].round(2).tolist(),
                   "mean_offdiag_cosine_between_positions": float((gram.sum() - 16) / (16 * 15))}
            if self.tokens is not None:
                res["mean_max_cosine_to_vocab"] = float((self.tokens.En @ zn.T).max(0).mean())
            return res
        if name == "z_slice":
            p, s, e = int(a["position"]) - 1, int(a["start"]), int(a["stop"])
            if not (0 <= p < 16 and 0 <= s < e <= z.shape[1]) or e - s > self.max_slice:
                raise ValueError(f"need 0 <= start < stop <= 1536 and stop-start <= {self.max_slice}")
            return {"values": z[p, s:e].round(3).tolist()}
        if self.tokens is None:
            raise RuntimeError("token space not loaded")
        p = int(a["position"]) - 1
        if not 0 <= p < 16:
            raise ValueError("position must be in 1..16")
        v = z[p]
        if name == "nearest_tokens":
            k, metric = int(a.get("k", 10)), a.get("metric", "cosine")
            sc = self.tokens.En @ (v / (np.linalg.norm(v) + 1e-9)) if metric == "cosine" else self.tokens.E @ v
            top = np.argsort(-sc)[:min(k, 20)]
            return {"tokens": [{"token": self.tokens.decode(i), "score": round(float(sc[i]), 4)} for i in top]}
        if name == "token_scores":
            out = {}
            for w in a["words"][:20]:
                ids = self.tokens.encode(w)
                if not ids:
                    continue
                e = self.tokens.E[ids[0]]
                out[w] = {"cos": round(float(e @ v / (np.linalg.norm(e) * np.linalg.norm(v) + 1e-9)), 4),
                          "dot": round(float(e @ v), 3), "n_tokens": len(ids)}
            return out
        raise KeyError(f"unknown tool {name}")

    def queried_log(self) -> list[int]:
        return self._qlog

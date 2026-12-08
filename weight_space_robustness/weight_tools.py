"""Constrained tool interface the LLM can use. NO shell/python/optimizer/gradient tools exist. The session object is
constructed with the DEV split only -- validation and test tensors are never reachable from here."""
import json
import torch
from .data import CLASSES
from .evaluate import evaluate_suite
from .attacks import pgd_linf, min_eps_search
from .models import n_params
from .patching import CandidateStore, PatchError, PatchLimits, resolve_index
from . import access
from .symbolic import compile_transforms, TRANSFORM_SPECS

class ToolError(Exception): pass

PATCH_DOC = ("Patch = {description, ops:[...]}. Selector 'index' = list with one entry per tensor dim, each 'all' | int | [ints] | {start,stop}. "
             "Ops: assign{param,index,values} | add{param,index,values} | scale{param,index,factor} | "
             "low_rank{param,rows,cols,u[rows x r],v[r x cols],alpha}. Values: scalar, nested list of the region's shape, or flat list. "
             "Conv filter edit: index [f,'all','all','all']; classifier row: index [class,'all'] on fc.weight. "
             "Limits are enforced and violating patches are rejected (see inspect_model.patch_limits).")

SYM_DOC = ("Transforms (computed exactly by the harness): " + "; ".join(f"{k}{{{', '.join(v)}}}" for k, v in TRANSFORM_SPECS.items()) +
           ". Each transform is an object {\"transform\": name, ...fields}. smooth_conv_filters adds alpha * (4-neighbour Laplacian within each 3x3 kernel), which preserves each filter's weight sum. "
           "A conv3 channel owns 9 consecutive fc input columns (feature = ch*9 + row*3 + col). Limits are enforced (see inspect_model.patch_limits).")

def tool_specs(mode, condition=None, edit_mode="numeric"):
    """condition None = legacy full-information tool set (original pilots). Otherwise A/B/C per weight_space_robustness/access.py; edit_mode symbolic|numeric."""
    fl = access.flags(condition)
    T = lambda n, d, p, req=(): {"type": "function", "name": n, "description": d,
                                  "parameters": {"type": "object", "properties": p, "required": list(req), "additionalProperties": False}}
    cand = {"candidate": {"type": "string", "description": "'orig' or a candidate id like 'c1' (default: current)"}}
    spec = [T("inspect_model", "Architecture, named modules, parameter shapes/counts, activations, metadata, budgets and patch limits.", {})]
    if fl["weights"]: spec.append(
        T("inspect_weights", "Retrieve statistics and/or numerical values of a weight tensor region. Bounded: refuses regions larger than the remaining weight-data budget.",
          {"param": {"type": "string"}, "index": {"type": "array", "items": {}, "description": "per-dim selector, see edit_weights"},
           "what": {"type": "string", "enum": ["stats", "values", "both"]}, **cand}, ["param"]))
    spec.append(T("inspect_failures", "Summary of PGD (L-inf) failures of a model on DEV data: confusions, margins, per-sample eps*" +
                  (", clean-vs-adversarial activation shifts per conv channel" if fl["shifts"] else " (aggregate/behavioural only; no per-channel activation diagnostics)") + ". Limited number of calls.", cand))
    sym = edit_mode == "symbolic" and mode != "interpret"
    if mode == "oneshot":
        spec.append(T("edit_symbolic", "Submit your ONE final symbolic edit. It is applied immediately and cannot be evaluated or revised. " + SYM_DOC,
                      {"transforms": {"type": "array", "items": {"type": "object"}}, "description": {"type": "string"}}, ["transforms"]) if sym else
                    T("edit_weights", "Submit your ONE final weight patch. It is applied immediately and cannot be evaluated or revised. " + PATCH_DOC,
                      {"patch": {"type": "object"}}, ["patch"]))
    elif mode == "feedback":
        spec += [T("edit_symbolic", "Propose a symbolic edit applied on top of `base` (default: current candidate); creates a new candidate (not auto-evaluated). " + SYM_DOC,
                   {"transforms": {"type": "array", "items": {"type": "object"}}, "base": {"type": "string"}, "description": {"type": "string"}}, ["transforms"]) if sym else
                 T("edit_weights", "Propose a patch applied on top of `base` (default: current candidate); creates a new candidate (not auto-evaluated). " + PATCH_DOC,
                   {"patch": {"type": "object"}, "base": {"type": "string"}}, ["patch"]),
                 T("evaluate_model", "Evaluate a candidate on DEV data (clean + PGD robust accuracy vs baseline). Costs one evaluation from a fixed budget.", {"candidate": {"type": "string"}}, ["candidate"]),
                 T("rollback", "Set the current candidate (e.g. 'orig' or an earlier id) used as default base.", {"to": {"type": "string"}}, ["to"]),
                 T("finish", "End the session. Final model is chosen by the harness's validation objective among evaluated candidates.", {"summary": {"type": "string"}})]
    elif mode == "interpret":
        spec.append(T("submit_predictions", "Submit components you believe contribute disproportionately to adversarial vulnerability. Recorded before any ablation test.",
                      {"components": {"type": "array", "items": {"type": "object", "properties": {"layer": {"type": "string", "enum": ["conv1", "conv2", "conv3"]},
                       "channel": {"type": "integer"}, "reason": {"type": "string"}}, "required": ["layer", "channel"]}}}, ["components"]))
    return spec

class EditSession:
    def __init__(self, model, dev_split, cfg, mode, condition=None, edit_mode="numeric"):
        assert mode in ("oneshot", "feedback", "interpret")
        assert condition is None or (condition in access.CONDITIONS and mode != "interpret"), "conditions A/B/C apply to oneshot/feedback only"
        assert edit_mode in access.EDIT_MODES
        self.mode, self.cfg, self.condition, self.edit_mode = mode, cfg, condition, edit_mode
        self.fl = access.flags(condition); self.forbidden = access.forbidden_tags(condition)
        self.access_log, self.violations, self.denied = [], [], []
        self.acfg = cfg["attack"] if "attack" in cfg else cfg
        self.b = cfg["budget"]; self.fi = cfg["failure_inspection"]
        self.limits = PatchLimits.from_cfg(cfg["patch_limits"])
        self.store = CandidateStore(model.eval(), self.limits)
        self._dev = dev_split                           # only dev data lives here
        self.floats_used = self.evals_used = self.fail_used = 0
        self.history, self.done, self.predictions = [], False, None
        self._fail_cache, self._base_eval = {}, None
        self.dev_tier = "dev"

    # ---- dispatch -------------------------------------------------------------------------------------------------
    def call(self, name, args):
        allowed = {s["name"] for s in self.specs()}
        if name not in allowed:
            self.denied.append(name)
            res = {"error": f"tool {name!r} not available in mode {self.mode!r}; available: {sorted(allowed)}"}
            self._log(name, args, res, "denied"); return res
        if self.done: return {"error": "session already finished"}
        try:
            res = getattr(self, "t_" + name)(**(args or {}))
        except (PatchError, ToolError) as e:
            res = {"error": access.sanitise_error(str(e), self.condition)}
        except TypeError as e:
            res = {"error": f"bad arguments: {e}"}
        tags = access.classify_output(res); bad = tags & self.forbidden
        if bad:                                   # defence in depth: never hand forbidden information to the model
            self.violations.append({"tool": name, "tags": sorted(bad)})
            res = {"error": f"internal access-control violation: output withheld ({sorted(bad)})"}
        self._log(name, args, res, "error" if "error" in res else "ok", tags - bad)
        self.history.append({"tool": name, "args": args, "result": res})
        return res

    def specs(self): return tool_specs(self.mode, self.condition, self.edit_mode)
    def system_prompt(self): return access.system_prompt(self.condition, self.edit_mode, self.mode)
    @property
    def edit_tool(self): return access.edit_tool(self.edit_mode)

    def _log(self, name, args, res, status, tags=()):
        out = json.dumps(res, default=float)
        self.access_log.append({"i": len(self.access_log), "tool": name, "args": args, "status": status, "info_tags": sorted(tags),
                                "out_chars": len(out), "out_sha": access.sha(out), "weight_floats_total": self.floats_used})

    def access_summary(self):
        """Exactly what information the model received (derived from actual outputs, not from intentions)."""
        ok = [e for e in self.access_log if e["status"] != "denied"]; tags = sorted({t for e in ok for t in e["info_tags"]})
        calls = {}
        for e in self.access_log: calls[e["tool"]] = calls.get(e["tool"], 0) + 1
        return {"condition": self.condition, "condition_name": access.CONDITIONS[self.condition]["name"] if self.condition else "legacy_full",
                "edit_mode": self.edit_mode, "tools_offered": sorted(s["name"] for s in self.specs()), "tool_calls": calls,
                "denied_calls": list(self.denied), "violations": list(self.violations), "info_tags_received": tags,
                "weight_values_received": "weight_values" in tags, "weight_floats_retrieved": self.floats_used,
                "activation_shift_received": "activation_shift" in tags, "failure_inspections": self.fail_used,
                "evals_used": self.evals_used, "forbidden_tags": sorted(self.forbidden)}

    # ---- inspection -----------------------------------------------------------------------------------------------
    def _sd(self, cand):
        cand = cand or self.store.current
        if cand not in self.store.cands: raise ToolError(f"unknown candidate {cand!r}; have {list(self.store.cands)}")
        return cand, self.store.cands[cand].sd

    def t_inspect_model(self):
        m = self.store.model
        return {"task": "10-class Fashion-MNIST image classifier; input [B,1,28,28] raw pixels in [0,1] (mean/std normalisation is applied INSIDE the model, buffers norm_mean/norm_std, not parameters).",
                "classes": CLASSES,
                "forward": "norm -> conv1(3x3,pad1) -> ReLU -> maxpool2 -> conv2(3x3,pad1) -> ReLU -> maxpool2 -> conv3(3x3,pad1) -> ReLU -> adaptive-avgpool -> flatten (channel-major: feature = ch*P*P + row*P + col) -> fc -> 10 logits",
                "modules": [{"name": n, "type": type(mod).__name__, **({"in": mod.in_channels, "out": mod.out_channels, "kernel": mod.kernel_size[0]} if hasattr(mod, "kernel_size") and hasattr(mod, "in_channels") else {})}
                            for n, mod in m.named_children()],
                "parameters": [{"name": n, "shape": list(p.shape), "numel": p.numel()} for n, p in m.named_parameters()],
                "total_params": n_params(m), "activations": "ReLU after conv1, conv2, conv3 (no batchnorm, no dropout)",
                "threat_model": "L-inf PGD on raw pixels; eps in {0.025,0.05,0.10,...}; goal: raise robust accuracy without lowering clean accuracy by more than ~2 points",
                "candidates": list(self.store.cands), "current": self.store.current, "mode": self.mode, "edit_tool": self.edit_tool,
                "budgets": self._budgets(), "patch_limits": self.cfg["patch_limits"],
                "rules": "No gradients, optimisers, training, or search tools exist; changes must be explicit weight edits." if self.condition is None else
                "No gradients, optimisers, training, or search tools exist."}

    def _budgets(self):
        w = {"weight_floats_remaining": self.b["max_weight_floats"] - self.floats_used} if self.fl["weights"] else {}
        return {**w, "evals_remaining": self.b["max_evals"] - self.evals_used if self.mode == "feedback" else 0,
                "inspect_failures_remaining": self.b["max_inspect_failures"] - self.fail_used}

    def t_inspect_weights(self, param, index=None, what="both", candidate=None):
        cand, sd = self._sd(candidate)
        if param not in self.store.params: raise ToolError(f"unknown parameter {param!r}; valid: {sorted(self.store.params)}")
        W = sd[param]; adv, shape = resolve_index(tuple(W.shape), index); adv = tuple(t.to(W.device) for t in adv); R = W[adv].double(); n = R.numel()
        out = {"param": param, "candidate": cand, "full_shape": list(W.shape), "region_shape": list(shape), "n": n,
               "stats": {"mean": R.mean().item(), "std": R.std().item() if n > 1 else 0., "min": R.min().item(), "max": R.max().item(),
                         "l1": R.abs().sum().item(), "l2": R.norm().item()}}
        if what in ("stats", "both") and len(shape) > 1 and shape[0] <= 64:
            out["l2_norm_per_slice_dim0"] = [round(v, 4) for v in R.reshape(shape[0], -1).norm(dim=1).tolist()]
        if n > 1:
            h = torch.histc(R.float(), bins=10, min=R.min().item(), max=R.max().item() + 1e-9)
            out["histogram_10bins"] = {"edges": [round(R.min().item(), 4), round(R.max().item(), 4)], "counts": [int(c) for c in h]}
        if what in ("values", "both"):
            left = self.b["max_weight_floats"] - self.floats_used
            if n > min(left, self.limits.max_values_per_op * 4):
                out["values_error"] = f"region has {n} values; limit this call to <= {min(left, self.limits.max_values_per_op*4)} (budget left {left}). Refine the index or use what='stats'."
            else:
                self.floats_used += n; out["values"] = _round(R.reshape(shape).float().tolist())
        return out

    def _model_for(self, cand): return self.store.model_for(cand)

    def t_inspect_failures(self, candidate=None):
        cand, _ = self._sd(candidate)
        if cand in self._fail_cache: return self._fail_cache[cand]
        if self.fail_used >= self.b["max_inspect_failures"]: raise ToolError("inspect_failures budget exhausted")
        self.fail_used += 1
        m = self._model_for(cand); x, y = self._dev.x, self._dev.y; eps = self.fi["eps"]; a = self.acfg
        t = a["tiers"]["standard"]
        xa, fooled = pgd_linf(m, x, y, eps, t["steps"], t["restarts"], "ce", a["rel_step"], a["seed"])
        with torch.no_grad():
            lc, ac = m(x, True); la, aa = m(xa, True)
        pc, pa = lc.argmax(1), la.argmax(1)
        def margin(l): return (l.gather(1, y[:, None])[:, 0] - l.masked_fill(torch.nn.functional.one_hot(y, 10).bool(), -1e9).max(1).values)
        mc, ma = margin(lc), margin(la)
        clean_ok = pc == y; succ = fooled & clean_ok
        conf = {}
        for yi, pi in zip(y[succ].tolist(), pa[succ].tolist()): conf[(yi, pi)] = conf.get((yi, pi), 0) + 1
        top = sorted(conf.items(), key=lambda kv: -kv[1])[:8]
        per_class = {CLASSES[c]: round((~fooled)[y == c].float().mean().item(), 3) for c in range(10)}
        k = self.fi["n_examples"]; ns = int(self.fi.get("min_eps_n", 500))
        ehat, cens = min_eps_search(m, x[:ns], y[:ns], 0.5, 8, 20, 1, a["rel_step"], a["seed"])
        q = torch.quantile(ehat, torch.tensor([.1, .25, .5, .75, .9], device=ehat.device)).tolist()
        shifts = {}
        for ln in (("conv1", "conv2", "conv3") if self.fl["shifts"] else ()):       # B never computes the diagnostic at all
            d = (aa[ln] - ac[ln]).abs().mean((0, 2, 3)); base = ac[ln].mean((0, 2, 3)) + 1e-6; rel = d / base
            top_ch = rel.topk(min(self.fi["top_channels"], len(rel))).indices.tolist()
            shifts[ln] = {"mean_abs_shift": round(d.mean().item(), 4),
                          "top_channels_by_relative_shift": [{"channel": c, "rel_shift": round(rel[c].item(), 3), "mean_clean_act": round(base[c].item(), 3)} for c in top_ch]}
        idx = torch.nonzero(succ[:ns]).flatten()[:k].tolist()
        ex = [{"dev_idx": i, "true": CLASSES[y[i].item()], "clean_pred": CLASSES[pc[i].item()], "adv_pred": CLASSES[pa[i].item()],
               "clean_margin": round(mc[i].item(), 2), "adv_margin": round(ma[i].item(), 2), "eps_star_est": round(ehat[i].item(), 4)} for i in idx]
        res = {"candidate": cand, "attack": f"PGD-Linf eps={eps}, {t['steps']} steps, {t['restarts']} restarts, dev data n={len(y)}",
               "clean_acc": round(clean_ok.float().mean().item(), 4), "robust_acc": round((~fooled).float().mean().item(), 4),
               "top_confusions_true_to_adv": [{"true": CLASSES[a_], "adv_pred": CLASSES[b_], "count": c} for (a_, b_), c in top],
               "robust_acc_per_class": per_class,
               "mean_clean_margin": {"robust_samples": round(mc[~fooled].mean().item(), 2), "fooled_samples": round(mc[succ].mean().item(), 2) if succ.any() else None},
               "mean_adv_margin_fooled": round(ma[succ].mean().item(), 2) if succ.any() else None,
               "eps_star_quantiles_10_25_50_75_90": [round(v, 4) for v in q], "eps_star_note": "attack-based upper-bound estimate on first %d dev samples; not certified" % ns,
               **({"activation_shift_clean_vs_adv": shifts} if self.fl["shifts"] else {}), "examples": ex}
        self._fail_cache[cand] = res
        return res

    # ---- editing / evaluation -------------------------------------------------------------------------------------
    def _oneshot_guard(self):
        if self.mode == "oneshot" and any(h["tool"] in ("edit_weights", "edit_symbolic") and "candidate" in h["result"] for h in self.history):
            raise ToolError("one-shot mode allows exactly one successful edit")

    def _edit_out(self, c):
        st = c.stats
        out = {"candidate": c.cid, "base": c.parent, "n_changed": st["n_changed"], "frac_changed": round(st["frac_changed"], 5)}
        if self.fl["weights"]:       # magnitudes are weight-derived (relative to ||W||) -> only conditions with weight access see them
            out.update({"l1": round(st["l1"], 4), "l2": round(st["l2"], 4), "linf": round(st["linf"], 4),
                        "per_tensor_rel_l2": {k: round(v["rel_l2"], 4) for k, v in st["per_tensor"].items()}})
        if self.mode == "oneshot": self.done = True; out["status"] = "committed; session over"
        else: out["status"] = "candidate created (not evaluated); use evaluate_model"
        return out

    def t_edit_weights(self, patch, base=None):
        self._oneshot_guard()
        c = self.store.propose(patch, base if self.mode == "feedback" else "orig")
        return self._edit_out(c)

    def t_edit_symbolic(self, transforms, base=None, description=""):
        self._oneshot_guard()
        b = (base or self.store.current) if self.mode == "feedback" else "orig"
        if b not in self.store.cands: raise PatchError(f"unknown base candidate {b!r}; have {list(self.store.cands)}")
        new = compile_transforms(transforms, self.store.cands[b].sd, self.store.params, self.limits)
        c = self.store.propose_sd(new, {"description": description, "transforms": transforms}, b)
        return self._edit_out(c)

    def _dev_eval(self, cid):
        m = self._model_for(cid)
        return evaluate_suite(m, self._dev.x, self._dev.y, self.acfg, self.dev_tier)

    def t_evaluate_model(self, candidate):
        cand, _ = self._sd(candidate)
        if self.evals_used >= self.b["max_evals"]: raise ToolError("evaluation budget exhausted")
        if self._base_eval is None: self._base_eval = self._dev_eval("orig")   # free baseline reference
        self.evals_used += 1
        r = self._base_eval if cand == "orig" else self._dev_eval(cand)
        self.store.cands[cand].evals.append(r)
        b = self._base_eval
        return {"candidate": cand, "data": "dev only", "clean_acc": round(r["clean"], 4), "clean_delta_vs_orig": round(r["clean"] - b["clean"], 4),
                "robust_acc": {str(e): round(v, 4) for e, v in r["robust"].items()},
                "robust_delta_vs_orig": {str(e): round(v - b["robust"][e], 4) for e, v in r["robust"].items()},
                "attack": "fresh PGD-Linf against this candidate (10 steps, 1 restart)",
                "evals_used": self.evals_used, "evals_remaining": self.b["max_evals"] - self.evals_used}

    def t_rollback(self, to):
        self.store.rollback(to); return {"current": to}

    def t_finish(self, summary=""):
        self.done = True; self.summary = summary; return {"status": "finished"}

    def t_submit_predictions(self, components):
        sizes = {"conv1": self.store.model.conv1.out_channels, "conv2": self.store.model.conv2.out_channels, "conv3": self.store.model.conv3.out_channels}
        for c in components:
            if c["layer"] not in sizes or not (0 <= c["channel"] < sizes[c["layer"]]): raise ToolError(f"invalid component {c}")
        if len({(c["layer"], c["channel"]) for c in components}) != len(components): raise ToolError("duplicate components")
        if not 1 <= len(components) <= 12: raise ToolError("submit between 1 and 12 components")
        self.predictions = components; self.done = True
        return {"status": "recorded before any ablation test"}

def _round(v):
    return round(v, 4) if isinstance(v, float) else [_round(i) for i in v]

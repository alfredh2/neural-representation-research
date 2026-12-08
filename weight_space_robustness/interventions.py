"""Track A: a reproducible benchmark of predefined weight interventions + local ground-truth evaluation.
Every intervention is a list of edits in the EXISTING edit language (inweights.apply_edits), with literal numbers rounded to 4 decimals (the rounded numbers ARE the
intervention: what Astra is shown is exactly what is applied and measured). Generation never looks at any model's predictions. Outcomes are computed locally on a labelled split.

Families: kernel_smooth (smoothing and the opposite, 'sharpen'), chan_scale (attenuate/amplify a conv channel), fc_head (classifier-head connections), lowrank (structured updates of fc.weight /
conv3.weight, incl. rank-1/2 truncations of a locally FITTED fc update as a source of genuinely beneficial AND (negated) harmful directions), local_perturb (noise confined to one filter/row, single spikes),
near_null (function-preserving ReLU rescaling, tiny noise, 1% scalings, negligible bias nudges)."""
import math, random
import numpy as np, torch
from .inweights import apply_edits
from .patching import PatchError
from . import cleanacc
from .evaluate import robust_correct

TAU_CLEAN = 0.5      # percentage points. PRE-DEFINED effect thresholds: |delta| < tau  => "same" (approximately unchanged)
TAU_ROB = 1.0        # percentage points (robust accuracy; attack/sampling noise floor ~0.1-0.3)
EPS = (0.025, 0.05)
FAMILIES = ("kernel_smooth", "chan_scale", "fc_head", "lowrank", "local_perturb", "near_null")

def label3(d, tau): return "up" if d >= tau else ("down" if d <= -tau else "same")
def _r(x, n=4): return round(float(x), n)
def _rl(t, n=4): return [_r(v, n) for v in t.flatten().tolist()]
def _rl2(t, n=4): return [[_r(v, n) for v in row] for row in t.tolist()]

def nb_matrix():
    """9x9 operator: mean of the 4 grid neighbours of each kernel tap (out-of-kernel neighbours replaced by the tap itself); rows sum to 1."""
    A = torch.zeros(9, 9)
    for r in range(3):
        for c in range(3):
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                rr, cc = r + dr, c + dc; A[r * 3 + c, (rr * 3 + cc) if 0 <= rr < 3 and 0 <= cc < 3 else r * 3 + c] += 0.25
    return A

def _scale(param, index, f): return {"op": "scale", "param": param, "index": index, "factor": _r(f)}

def fc_refit_delta(model, train, dev, epochs=30, seed=0):
    """LOCAL gradient fit of fc.weight on the train split (source of beneficial low-rank directions). Returns delta = W_fit - W_orig [10,288]. Never shown to Astra."""
    import copy; from .reftrain import fit
    m = copy.deepcopy(model); w0 = m.fc.weight.detach().clone()
    for n, p in m.named_parameters(): p.requires_grad = n.startswith("fc.")
    fit(m, train, epochs, 2e-3, 1e-4, seed, False, dev, params=[p for p in m.parameters() if p.requires_grad]); return (m.fc.weight.detach() - w0).cpu()

def generate(sd, seed, per_family=None, ft_delta=None):
    """-> list of dicts {id, family, subfamily, strength, direction, target, edits}. `per_family`: dict family->count (default 14 each). Order is shuffled; ids are opaque."""
    sd = {k: v.detach().cpu() for k, v in sd.items()}; rng = random.Random(seed); g = torch.Generator().manual_seed(seed); n = {f: 14 for f in FAMILIES}; n.update(per_family or {})
    A = nb_matrix(); I = torch.eye(9); S = (2 * I - A); out = []
    ch = {"conv1": 16, "conv2": 32, "conv3": 32}; Wn = lambda p: sd[p].double()
    def add(fam, sub, strength, direction, target, edits): out.append({"family": fam, "subfamily": sub, "strength": float(strength), "direction": direction, "target": target, "edits": edits})
    for _ in range(n["kernel_smooth"]):
        L = rng.choice(["conv1", "conv1", "conv2", "conv3"]); sharp = rng.random() < 0.25; b = rng.choice([0.1, 0.25, 0.5] if sharp else [0.1, 0.25, 0.5, 0.75, 1.0])
        flt = "all" if rng.random() < 0.5 else sorted(rng.sample(range(ch[L]), rng.choice([4, 8])))
        add("kernel_smooth", "sharpen" if sharp else "smooth", -b if sharp else b, "harm_prior" if sharp else "mixed", {"layer": L, "filters": flt},
            [{"op": "kernel_map", "param": f"{L}.weight", "filters": flt, "in_channels": "all", "matrix": _rl2(S if sharp else A, 4), "blend": b}])
    for _ in range(n["chan_scale"]):
        L = rng.choice(["conv1", "conv2", "conv3"]); c = rng.randrange(ch[L]); f = rng.choice([0.0, 0.4, 0.6, 0.8, 0.9, 1.15, 1.4, 2.0])
        add("chan_scale", "scale", math.log(max(f, 0.05)), "mixed", {"layer": L, "channel": c}, [_scale(f"{L}.weight", [c, "all", "all", "all"], f), _scale(f"{L}.bias", [c], f)])
    for _ in range(n["fc_head"]):
        sub = rng.choice(["col_scale", "row_scale", "bias_shift", "global_scale"])
        if sub == "col_scale":
            c = rng.randrange(32); f = rng.choice([0.0, 0.3, 0.6, 1.3, 1.8]); add("fc_head", sub, math.log(max(f, 0.05)), "mixed", {"layer": "fc", "channel": c}, [_scale("fc.weight", ["all", {"start": 9 * c, "stop": 9 * c + 9}], f)])
        elif sub == "row_scale":
            k = rng.randrange(10); f = rng.choice([0.3, 0.6, 1.25, 1.8]); add("fc_head", sub, math.log(f), "mixed", {"layer": "fc", "class": k}, [_scale("fc.weight", [k, "all"], f)])
        elif sub == "bias_shift":
            k = rng.randrange(10); d = rng.choice([-0.4, -0.25, -0.15, -0.05, 0.05, 0.15, 0.25, 0.4]); add("fc_head", sub, d, "mixed", {"layer": "fc", "class": k}, [{"op": "add", "param": "fc.bias", "index": [k], "values": d}])
        else:
            f = rng.choice([0.5, 0.8, 1.25, 2.0]); add("fc_head", sub, math.log(f), "mixed", {"layer": "fc"}, [_scale("fc.weight", ["all", "all"], f)])
    for _ in range(n["lowrank"]):
        sub = rng.choice(["fc_fitted", "fc_fitted", "fc_random", "conv1_random"])
        if sub == "fc_fitted" and ft_delta is not None:
            dl = rng.choice(ft_delta if isinstance(ft_delta, (list, tuple)) else [ft_delta]); r = rng.choice([1, 2, 4]); a = rng.choice([-2.0, -1.0, -0.5, 0.5, 1.0, 1.5, 2.5]); D = dl.double().clone()
            if rng.random() < 0.5:                                                        # restrict the fitted update to a random subset of conv3 channels (diversifies directions)
                keep = rng.sample(range(32), rng.choice([8, 16])); m_ = torch.zeros(288, dtype=torch.float64)
                for c_ in keep: m_[9 * c_:9 * c_ + 9] = 1
                D = D * m_
            U, Sg, Vh = torch.linalg.svd(D, full_matrices=False); u, v = (U[:, :r] * Sg[:r]), Vh[:r]
            add("lowrank", sub, a, "mixed", {"layer": "fc"}, [{"op": "low_rank", "param": "fc.weight", "rows": "all", "cols": "all", "u": _rl2(u, 4), "v": _rl2(v, 4), "alpha": a}])
        else:
            P = "conv1.weight" if sub == "conv1_random" else "fc.weight"; W = sd[P].reshape(sd[P].shape[0], -1).double(); r = rng.choice([1, 2]); rel = rng.choice([0.05, 0.1, 0.2, 0.3, 0.45])
            u = torch.randn(W.shape[0], r, generator=g, dtype=torch.float64); v = torch.randn(r, W.shape[1], generator=g, dtype=torch.float64)
            u, v = u / u.norm(), v / v.norm(); a = rel * W.norm().item(); add("lowrank", sub, rel, "harm_prior", {"layer": P.split(".")[0]}, [{"op": "low_rank", "param": P, "rows": "all", "cols": "all", "u": _rl2(u, 4), "v": _rl2(v, 4), "alpha": _r(a, 4)}])
    for _ in range(n["local_perturb"]):
        sub = rng.choice(["filter_noise", "filter_noise", "row_noise", "spike"]); s = rng.choice([0.3, 0.6, 1.0, 1.5])
        if sub == "filter_noise":
            L = rng.choice(["conv1", "conv2", "conv3"]); c = rng.randrange(ch[L]); W = sd[f"{L}.weight"][c]; z = torch.randn(W.shape, generator=g) * W.std() * s
            add("local_perturb", sub, s, "harm_prior", {"layer": L, "channel": c}, [{"op": "add", "param": f"{L}.weight", "index": [c, "all", "all", "all"], "values": _rl(z)}])
        elif sub == "row_noise":
            k = rng.randrange(10); W = sd["fc.weight"][k]; z = torch.randn(W.shape, generator=g) * W.std() * s
            add("local_perturb", sub, s, "harm_prior", {"layer": "fc", "class": k}, [{"op": "add", "param": "fc.weight", "index": [k, "all"], "values": _rl(z)}])
        else:
            k = rng.randrange(10); cols = sorted(rng.sample(range(288), 3)); W = sd["fc.weight"]; sg = [rng.choice([-1, 1]) for _ in cols]
            add("local_perturb", sub, s * 3, "harm_prior", {"layer": "fc", "class": k}, [{"op": "add", "param": "fc.weight", "index": [k, j], "values": _r(sg_ * 3 * W.std().item() * s)} for j, sg_ in zip(cols, sg)])
    for _ in range(n["near_null"]):
        sub = rng.choice(["fp_rescale", "fp_rescale", "tiny_noise", "scale_1pct", "bias_nudge"])
        if sub == "fp_rescale":
            L = rng.choice([1, 2]); c = rng.randrange(16 if L == 1 else 32); f = rng.choice([0.6, 0.8, 1.25, 1.6])
            add("near_null", sub, math.log(f), "null_exact", {"layer": f"conv{L}", "channel": c}, [_scale(f"conv{L}.weight", [c, "all", "all", "all"], f), _scale(f"conv{L}.bias", [c], f), _scale(f"conv{L+1}.weight", ["all", c, "all", "all"], 1.0 / f)])
        elif sub == "tiny_noise":
            k = rng.randrange(10); W = sd["fc.weight"][k]; z = torch.randn(W.shape, generator=g) * W.std() * rng.choice([0.005, 0.01, 0.02])
            add("near_null", sub, 0.01, "null_prior", {"layer": "fc", "class": k}, [{"op": "add", "param": "fc.weight", "index": [k, "all"], "values": _rl(z, 5)}])
        elif sub == "scale_1pct":
            L = rng.choice(["conv1", "conv2", "conv3"]); c = rng.randrange(ch[L]); f = rng.choice([0.99, 1.01]); add("near_null", sub, math.log(f), "null_prior", {"layer": L, "channel": c}, [_scale(f"{L}.weight", [c, "all", "all", "all"], f)])
        else:
            L = rng.choice(["conv1", "conv2", "conv3"]); c = rng.randrange(ch[L]); d = rng.choice([-0.002, 0.002]); add("near_null", sub, d, "null_prior", {"layer": L, "channel": c}, [{"op": "add", "param": f"{L}.bias", "index": [c], "values": d}])
    rng.shuffle(out)
    for i, it in enumerate(out): it["id"] = f"s{seed}_{i:03d}"
    return out

def generate_valid(sd, seed, limits, params, per_family=None, ft_delta=None, oversample=3):
    """Rejection-sample so every kept intervention passes the standard validator; drops exact duplicates (same edits); exactly per_family[f] (default 14) per family where achievable.
    Selection depends only on validity and duplication, never on outcomes or on any model's predictions."""
    import json
    want = {f: 14 for f in FAMILIES}; want.update(per_family or {}); pool = generate(sd, seed, {f: n * oversample for f, n in want.items()}, ft_delta); kept, seen, cnt = [], set(), {f: 0 for f in FAMILIES}
    for it in pool:
        key = json.dumps(it["edits"], sort_keys=True)
        if key in seen or cnt[it["family"]] >= want[it["family"]]: continue
        try: apply_intervention(it, sd, params, limits)
        except PatchError: continue
        seen.add(key); cnt[it["family"]] += 1; kept.append(it)
    rng = random.Random(seed + 1); rng.shuffle(kept)
    for i, it in enumerate(kept): it["id"] = f"s{seed}_{i:03d}"
    return kept

def apply_intervention(it, sd0, params, limits):
    """-> (new_sd, stats) or raises PatchError. Uses the same validator as every other experiment."""
    return apply_edits(it["edits"], sd0, params, limits)

# ---- ground truth ----------------------------------------------------------------------------------------------------------------------------
def ground_truth(items, sd0, template, split, cfg, limits, log=lambda *a: None):
    """Clean acc / CE / per-class and PGD (standard tier) robust accuracy at EPS on `split`, paired with the original (same attack seeds). Items the validator rejects are marked rejected."""
    a = cfg["attack"] if "attack" in cfg else cfg; params = {n for n, _ in template.named_parameters()}; x, y = split.x, split.y
    def ev(model):
        m = cleanacc.clean_metrics(model, x, y); r = {e: robust_correct(model, x, y, e, "standard", a).float().mean().item() for e in EPS}; return m, r
    template.load_state_dict(sd0); template.eval(); o_m, o_r = ev(template); res = []
    for i, it in enumerate(items):
        try: new, st = apply_intervention(it, sd0, params, limits)
        except PatchError as e: res.append({"id": it["id"], "rejected": str(e)[:200]}); continue
        template.load_state_dict(new); template.eval(); m, r = ev(template); es = cleanacc.edit_stats(sd0, new)
        res.append({"id": it["id"], "rejected": None, "d_clean": (m["acc"] - o_m["acc"]) * 100, "d_ce": m["ce"] - o_m["ce"], "d_rob025": (r[0.025] - o_r[0.025]) * 100, "d_rob05": (r[0.05] - o_r[0.05]) * 100,
                    "d_per_class": {k: (m["per_class_acc"][k] - o_m["per_class_acc"][k]) * 100 for k in o_m["per_class_acc"]}, "n_changed": es["changed"], "changed_fraction": es["changed_fraction"],
                    "global_rel_l2": es["global_rel_l2"], "max_abs": es["max_abs"], "max_tensor_rel_l2": max(v["rel_l2"] for v in es["per_tensor"].values()), "pred_changes": int((np.array(m["pred"]) != np.array(o_m["pred"])).sum())})
        if (i + 1) % 20 == 0: log(f"  {i+1}/{len(items)}")
    template.load_state_dict(sd0); return {"orig": {"clean": o_m["acc"], "ce": o_m["ce"], "rob": {str(e): v for e, v in o_r.items()}}, "outcomes": res}

def attach_labels(res):
    for r in res:
        if r.get("rejected"): continue
        r["l_clean"] = label3(r["d_clean"], TAU_CLEAN); r["l_rob025"] = label3(r["d_rob025"], TAU_ROB); r["l_rob05"] = label3(r["d_rob05"], TAU_ROB)
    return res

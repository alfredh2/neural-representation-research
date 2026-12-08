"""Comparison framework for the weight-access ablation: reads result JSONs (conditions A/B/C x edit mode, heuristic H), validates that the runs are
comparable (same design fingerprint), and reports clean/robust accuracy deltas, edit sparsity/magnitude, evaluation calls and ACTUAL API spend."""
import json, pathlib, statistics as st, csv

def _f(d, k): return d.get(k) if k in d else d.get(str(k))
def load_runs(paths):
    runs = []
    for p in paths:
        d = json.loads(pathlib.Path(p).read_text())
        if "condition" in d: d["_file"] = str(p); runs.append(d)
    return runs

def label(r): return f"{r['condition']}:{r['edit_mode']}" if r["condition"] != "H" else "H:symbolic-heuristic"

def row(r, eps=(0.025, 0.05, 0.1)):
    d, e, u, ac = r["delta"], r.get("edit") or {}, r.get("usage", {}), r.get("access", {})
    sd = d["robust_strong"]; ss = d["robust_standard"]; nf = lambda m, k: {float(a): b for a, b in m.items()}[k]
    rel = (e.get("per_tensor") or {})
    out = {"run": pathlib.Path(r["_file"]).stem, "group": label(r), "backend": r.get("backend"), "tag": r.get("tag"), "selected": r.get("selected"), "mock": r.get("is_mock", False),
           "d_clean": d["clean"] * 100, **{f"d_strong_{x}": nf(sd, x) * 100 for x in eps}, **{f"d_std_{x}": nf(ss, x) * 100 for x in eps},
           "d_min_eps_median": d.get("min_eps_median"), "clean_ok": r.get("constraint_clean_drop_ok"),
           "n_changed": e.get("n_changed", 0), "frac_changed": e.get("frac_changed", 0.0), "l2": e.get("l2", 0.0), "linf": e.get("linf", 0.0),
           "max_rel_l2": max([v["rel_l2"] for v in rel.values()], default=0.0), "tensors": ",".join(e.get("tensors", [])),
           "dev_evals": r.get("evals_used"), "llm_calls": r.get("n_llm_calls"), "usd": u.get("cost_usd", 0.0),
           "in_tok": u.get("input_tokens"), "out_tok": u.get("output_tokens"), "reason_tok": u.get("reasoning_tokens"),
           "weight_floats": ac.get("weight_floats_retrieved"), "weights_seen": ac.get("weight_values_received") or ("weight_stats" in ac.get("info_tags_received", [])),
           "shifts_seen": ac.get("activation_shift_received"), "violations": len(ac.get("violations", []) or []), "masking_flags": len(r.get("masking_flags") or [])}
    return out

SHARED = ("attack_sha", "patch_limits", "seed", "baseline_ckpt_sha", "n_dev", "n_val", "selection")     # must match across ALL methods incl. the heuristic
LLM_ONLY = ("budget", "failure_inspection", "llm")                                                        # must match across LLM runs

def design_issues(runs, ignore=()):
    """Differences in the design fingerprint between runs (empty list = comparable)."""
    issues = []; name = lambda r: pathlib.Path(r["_file"]).stem
    for r in runs:
        if r.get("design") is None: issues.append(f"{name(r)}: no design fingerprint")
    ok = [r for r in runs if r.get("design")]
    for keys, group in ((SHARED, ok), (LLM_ONLY, [r for r in ok if r["condition"] != "H"])):
        if not group: continue
        ref = group[0]
        for r in group[1:]:
            for k in [k for k in keys if k not in ignore]:
                if r["design"].get(k) != ref["design"].get(k): issues.append(f"{name(r)}: {k} differs from {name(ref)}")
    return issues

def aggregate(rows, keys):
    out = {}
    for g in sorted({r["group"] for r in rows}):
        rs = [r for r in rows if r["group"] == g]; a = {"n": len(rs)}
        for k in keys:
            v = [r[k] for r in rs if r[k] is not None]
            a[k] = (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0) if v else (None, None)
        out[g] = a
    return out

KEYS = ["d_clean", "d_strong_0.025", "d_strong_0.05", "d_strong_0.1", "n_changed", "frac_changed", "l2", "max_rel_l2", "dev_evals", "llm_calls", "usd"]
def fmt(m, s, p=2): return "-" if m is None else (f"{m:.{p}f}" if not s else f"{m:.{p}f} ± {s:.{p}f}")

def markdown(runs, rows, issues, note=""):
    splits = sorted({r.get('report_split', 'test') for r in runs}); sp = '/'.join(x.upper() for x in splits)
    L = ["# Weight-access ablation: comparison", "", note, "",
         f"Deltas are percentage points vs the unedited seed-matched classifier on the {sp} split (strong PGD: 100 steps x 5 restarts, CE+margin; fresh attack per model), "
         "reported for the single candidate the harness selected on VALIDATION. Selection and all LLM-visible data use dev/val only." + (" **Reported split = selection split: numbers are optimistically biased (winner's curse).**" if "VAL" in sp else ""), ""]
    L += ["## Comparability checks", ""] + ([f"- **MISMATCH** {i}" for i in issues] if issues else ["- All runs share attack config, patch limits, budgets, seed, checkpoint hash and split sizes."])
    if any(r["mock"] for r in rows): L += ["", "> **Contains MOCK runs - plumbing only; the numbers mean nothing scientifically.**"]
    L += ["", "## Per run", "", "| run | sel | Δclean | Δrob@.025 | Δrob@.05 | Δrob@.10 | changed (frac) | L2 | max relL2 | dev evals | LLM calls | API $ | weight floats | weights seen | shifts seen |", "|" + "---|" * 15]
    for r in rows:
        L.append(f"| {r['run']} | {r['selected']} | {r['d_clean']:+.2f} | {r['d_strong_0.025']:+.2f} | {r['d_strong_0.05']:+.2f} | {r['d_strong_0.1']:+.2f} | {r['n_changed']} ({r['frac_changed']*100:.1f}%) | "
                 f"{r['l2']:.3f} | {r['max_rel_l2']:.3f} | {r['dev_evals']} | {r['llm_calls']} | {r['usd']:.3f} | {r['weight_floats']} | {r['weights_seen']} | {r['shifts_seen']} |")
    ag = aggregate(rows, KEYS)
    L += ["", "## Per group (mean ± sd over replicate runs; n=1 means no spread estimate)", "", "| group | n | Δclean | Δrob@.025 | Δrob@.05 | Δrob@.10 | changed | frac | L2 | dev evals | LLM calls | API $ (mean) |", "|" + "---|" * 12]
    for g, a in ag.items():
        L.append(f"| {g} | {a['n']} | {fmt(*a['d_clean'])} | {fmt(*a['d_strong_0.025'])} | {fmt(*a['d_strong_0.05'])} | {fmt(*a['d_strong_0.1'])} | {fmt(*a['n_changed'],0)} | {fmt(*a['frac_changed'],4)} | {fmt(*a['l2'],3)} | {fmt(*a['dev_evals'],1)} | {fmt(*a['llm_calls'],1)} | {fmt(a['usd'][0],None,3)} |")
    tot = sum(r["usd"] for r in rows if not r["mock"])
    L += ["", f"**Actual API spend across the real runs above: ${tot:.3f}.**", "",
          "## Contrasts (difference of group means at eps=0.05, percentage points; descriptive - not a significance test)", ""]
    g = lambda k: ag[k]["d_strong_0.05"][0] if k in ag else None
    for a, b, what in (("C:symbolic", "A:symbolic", "adding weight access to diagnostics (C-A)"), ("C:symbolic", "B:symbolic", "adding diagnostics to weight access (C-B)"),
                       ("A:symbolic", "B:symbolic", "diagnostics-only vs weights-only (A-B)"), ("A:symbolic", "H:symbolic-heuristic", "LLM on diagnostics vs deterministic heuristic (A-H)"),
                       ("C:numeric", "C:symbolic", "numeric vs symbolic edits at full information (C_num - C_sym)")):
        if g(a) is not None and g(b) is not None: L.append(f"- {what}: {g(a)-g(b):+.2f}")
    return "\n".join(L) + "\n"

def write(paths, out_dir, note="", ignore=()):
    runs = load_runs(paths); rows = [row(r) for r in runs]; issues = design_issues(runs, ignore); out = pathlib.Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.md").write_text(markdown(runs, rows, issues, note))
    if rows:
        with open(out / "comparison.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out / "comparison.json").write_text(json.dumps({"rows": rows, "design_issues": issues}, default=float, indent=1)); return rows, issues

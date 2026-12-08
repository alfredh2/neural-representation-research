"""Draw the six report figures from results/*.json into figures/ as 300-dpi PNG. No model, data or API access.
  python scripts/generate_figures.py"""
import json
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "figures"
load = lambda name: json.load(open(REPO / "results" / f"{name}.json"))


def save(fig, name):
    fig.savefig(FIG / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)


# ============================================================ Study I: soft-prompt verbalization
SP_STYLE = {"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
            "axes.edgecolor": "#666666", "axes.linewidth": 0.7, "xtick.color": "#444444", "ytick.color": "#444444", "axes.labelcolor": "#191919"}
BLUE, ORANGE, AQUA, VIOLET, RED, GREY = "#257de0", "#f47230", "#00b894", "#6a4ce2", "#ec4647", "#8a8a8a"


def band(a, x, m, ci, c, **k):
    a.errorbar(x, m, yerr=[np.array(m) - np.array([c_[0] for c_ in ci]), np.array([c_[1] for c_ in ci]) - np.array(m)], color=c, capsize=2.5, lw=1.4, elinewidth=0.9, **k)


def soft_prompt_figures():
    R = load("soft_prompt_verbalization")
    B = R["behaviour_benchmark_small_vocab"]
    Ns = [64, 128, 256, 512, 1024]
    tab = {n: B["by_N"][str(n)] for n in Ns}
    fits1024 = B["soft_prompt_N1024_five_fits"]
    V = R["large_vocab_novel_words_N1024"]
    vocab, fit_nov = V["conditions"], V["per_fit_novel"]
    comp = {n: R["compositional_tier_gate"]["by_N"][str(n)] for n in (8, 12, 16, 32)}
    dec = R["decoders"]
    SPL = ["train_seen", "val", "heldout_seed", "heldout_param"]
    enc = R["shared_encoder"]["refinement"]
    fig, ax = plt.subplots(1, 3, figsize=(11.6, 3.6), gridspec_kw={"width_ratios": [1.05, 1.15, 0.95]})
    a = ax[0]; x = np.arange(len(Ns))
    band(a, x - 0.04, [tab[n]["soft_prompt"] for n in Ns], [tab[n]["soft_ci"] for n in Ns], BLUE, marker="o", ms=4.5, label="Soft prompt (1 fit)")
    band(a, x + 0.04, [tab[n]["desc_1sample"] for n in Ns], [tab[n]["desc_ci"] for n in Ns], ORANGE, marker="s", ms=4.5, label="Frontier description (1 sample)")
    a.plot(x[2:], [tab[n]["desc_5sample_mean"] for n in Ns[2:]], ls="none", marker="D", mfc="white", mec=ORANGE, ms=5, label="Description, mean of 5 samples")
    a.plot(x[4], np.mean(fits1024), marker="*", color=BLUE, mfc="white", ms=10, ls="none", label="Soft prompt, mean of 5 fits")
    a.plot(x, [tab[n]["constant"] for n in Ns], ls="--", color=GREY, lw=1, label="Constant-label floor")
    a.axhline(B["true_instruction_mean"], ls=":", color=GREY, lw=1); a.text(3.0, 0.775, "true instruction 0.767", color="#555", fontsize=7)
    a.set_xticks(x); a.set_xticklabels(Ns); a.set_xlabel("Training pairs N"); a.set_ylabel("Agreement with target"); a.set_ylim(0.5, 1.0)
    a.set_title("A  Learned behaviour, small vocabulary", loc="left", fontsize=8.5, fontweight="bold"); a.legend(frameon=False, fontsize=6.3, loc="lower left", bbox_to_anchor=(0.02, 0.2))
    b = ax[1]
    order = [("soft_prompt_8fit_mean", "Soft prompt (mean of 8 fits)", BLUE), ("program_raw1024_told_new", "Program from raw examples\n(told words are new)", ORANGE),
             ("short_prose_1024", "Short prose description", ORANGE), ("program_from_z_readout_1024", "Program from z readout (1024 probes)", VIOLET),
             ("program_from_target_labels_same_probes", "Program from target labels, same probes", VIOLET), ("program_raw1024_NOT_told", "Program from raw examples\n(NOT told words are new)", RED),
             ("true_instruction", "True instruction", GREY), ("constant_label", "Constant label", GREY), ("carrier_no_z", "Carrier without z", GREY)]
    for i, (k, lab, c) in enumerate(order[::-1]):
        v = vocab[k]; b.errorbar(v["mean"], i, xerr=[[v["mean"] - v["ci95_over_13_behaviours"][0]], [v["ci95_over_13_behaviours"][1] - v["mean"]]], fmt="o", color=c, ms=5, capsize=2.5, lw=1.2)
        b.text(v["mean"] + (0.0 if True else 0), i + 0.33, f"{v['mean']:.3f}", fontsize=6.5, ha="center", color="#333")
    for f_, v in fit_nov.items(): b.plot(v, len(order) - 1, "|", color=BLUE, ms=7, alpha=.7)
    b.set_yticks(range(len(order))); b.set_yticklabels([o[1] for o in order[::-1]], fontsize=6.8); b.set_xlim(0.1, 1.02)
    b.set_xlabel("Agreement on novel-word test sentences"); b.set_title("B  Novel words, N = 1024", loc="left", fontsize=8.5, fontweight="bold")
    c_ = ax[2]; xs = np.arange(4); Nc = [8, 12, 16, 32]
    band(c_, xs - 0.05, [comp[n]["soft"] for n in Nc], [comp[n]["soft_ci"] for n in Nc], BLUE, marker="o", ms=4.5, label="Soft prompt")
    band(c_, xs + 0.05, [comp[n]["think"] for n in Nc], [comp[n]["think_ci"] for n in Nc], ORANGE, marker="s", ms=4.5, label="Thinking + self-check")
    band(c_, xs, [comp[n]["direct"] for n in Nc], [comp[n]["direct_ci"] for n in Nc], GREY, marker="^", ms=4.5, label="Direct code reply")
    c_.axhline(comp[8]["floor"], ls="--", color=GREY, lw=1); c_.text(1.5, comp[8]["floor"] - 0.02, "majority-label floor", ha="center", fontsize=6.8, color="#555", bbox=dict(fc="white", ec="none", pad=1))
    c_.set_xticks(xs); c_.set_xticklabels(Nc); c_.set_xlabel("Training examples N"); c_.set_ylabel("Domain accuracy (301 inputs)"); c_.set_ylim(0.5, 0.86)
    c_.set_title("C  Compositional rules, Qwen3-4B", loc="left", fontsize=8.5, fontweight="bold"); c_.legend(frameon=False, fontsize=6.6, loc="upper left")
    fig.tight_layout(w_pad=1.2); save(fig, "soft_prompt_fidelity")

    fig, ax = plt.subplots(1, 2, figsize=(10.4, 3.8), gridspec_kw={"width_ratios": [1.15, 1.0]})
    a = ax[0]; hd = dec["views_canonical_retrieval_ckpt (HEADLINE: 97/13/0)"]["splits"]; names = {"train_seen": "Seen z\n(train)", "val": "New functions\n(val)", "heldout_seed": "New seed,\nknown function", "heldout_param": "New parameter,\nknown family"}
    w = 0.36
    for j, (key, col, lab) in enumerate([("family_acc", AQUA, "Family correct"), ("exact", BLUE, "Exact (family + parameters)")]):
        vals = [hd[s][key] for s in SPL]; ci = [hd[s]["family_wilson95" if key == "family_acc" else "exact_wilson95"] for s in SPL]
        xs_ = np.arange(4) + (j - .5) * w
        a.bar(xs_, vals, w * .92, color=col, label=lab)
        a.errorbar(xs_, vals, yerr=[[v - c[0] for v, c in zip(vals, ci)], [c[1] - v for v, c in zip(vals, ci)]], fmt="none", ecolor="#222", capsize=2, lw=0.9)
        for xx, v, s in zip(xs_, vals, SPL): a.text(xx, min(v + 0.1, 1.04) if False else max(ci[SPL.index(s)][1], v) + 0.02, f"{round(v*hd[s]['n_rows'])}/{hd[s]['n_rows']}", ha="center", fontsize=5.8)
    a.axhline(0.25, ls="--", color=GREY, lw=1); a.text(3.6, 0.26, "family chance", fontsize=6.5, ha="right", color="#555")
    a.set_xticks(range(4)); a.set_xticklabels([names[s] for s in SPL], fontsize=6.5); a.set_ylim(0, 1.3); a.set_yticks([0, .2, .4, .6, .8, 1.0]); a.set_ylabel("Fraction of decoded descriptions")
    a.legend(frameon=False, fontsize=6.8, loc="upper right", ncol=2); a.set_title("A  Decoder generalization", loc="left", fontsize=8.5, fontweight="bold")
    a.text(0.0, -0.3, "n = 30 z per split from 6-16 functions; Wilson 95% CI treats z as independent (optimistic).", transform=a.transAxes, fontsize=6.3, color="#555")
    b = ax[1]
    cat = {"Independent (free z)": (BLUE, "o"), "Shared encoder": (ORANGE, "s"), "Encoder + test-time refinement": (AQUA, "^")}
    pts = defaultdict(list)
    free = enc["refine_lam1_s0_lr0.003.json"][0]; pts["Independent (free z)"].append((free["dist_ratio_held"], free["agree_novel_held_random"]))
    for fn, lst in enc.items():
        line = []
        for e in lst[1:]:
            k = int(e["tag"].split("+")[1].split("steps")[0]); grp = "Shared encoder" if k == 0 else "Encoder + test-time refinement"
            pts[grp].append((e["dist_ratio_held"], e["agree_novel_held_random"])); line.append((e["dist_ratio_held"], e["agree_novel_held_random"]))
        b.plot(*zip(*line), color="#bbbbbb", lw=0.8, zorder=1)
    for g, (c, m) in cat.items():
        xy = pts[g]; b.scatter(*zip(*xy), color=c, marker=m, s=34, label=f"{g} (n={len(xy)})", zorder=3, edgecolor="white", linewidth=.6)
    b.set_xlabel("Same / different-function distance ratio (lower = more consistent)"); b.set_ylabel("Agreement, held-out behaviours, novel words")
    b.set_xlim(0, 1.05); b.set_ylim(0.72, 0.95); b.legend(frameon=False, fontsize=6.8, loc="upper left"); b.set_title("B  Consistency vs fidelity", loc="left", fontsize=8.5, fontweight="bold")
    b.text(0.0, -0.3, "Grey lines join one run's refinement trajectory (k = 0, 10, 25, 50, 100/150 steps). Aggregates only; no CI available.", transform=b.transAxes, fontsize=6.3, color="#555")
    fig.tight_layout(w_pad=2); save(fig, "soft_prompt_verbalization")


# ============================================================ Study II: logical subspaces
LS_STYLE = {"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 8.5,
            "axes.labelsize": 8, "legend.fontsize": 7, "legend.frameon": False}
LS_GREY = "#8a8f98"


def panel(ax, s):
    ax.text(-0.14, 1.08, s, transform=ax.transAxes, fontsize=11, fontweight="bold", va="top")


def logical_subspace_figures():
    GREY = LS_GREY
    R = load("logical_subspaces")
    splits, conds = ["items", "families", "nonwords"], ["intact", "retain", "ablate"]
    phase0 = R["mvs_rank2_layer22"]["accuracy"]
    N = R["native_concentration_consensus_logic"]
    nat, haar, shuf = N["native"], N["true_haar_n20"], N["shuffled_alignment"]
    fam = {k: {"share_heldout": {"mean": v["share_heldout_mean"]}} for k, v in R["stage0_generic_floor_heldout_top1pct"].items()}
    s3 = {int(k): v for k, v in R["signed_reconstruction_logic_heldout"].items()}
    E = R["causal_E_gap_logic"]
    e_native = {int(k): v for k, v in E["native_topk"].items()}
    e_act = {int(k): v for k, v in E["activation_only_topk"].items()}
    e_ctrl = {f: {int(k): v for k, v in d.items()} for f, d in E["controls"].items()}
    fmts = ["num_orig", "num_rev", "ab_orig", "ab_rev", "yn"]
    fmt_tab, ctrl_tab = R["format_logit_controls_768_items_3_seeds"], R["language_identification_and_other_controls_n128"]
    transplant = R["transplantation_num_orig_896_trials_transfer"]
    fig, ax = plt.subplots(2, 2, figsize=(7.4, 6.0))
    a = ax[0, 0]
    w = 0.26
    cc3 = {"intact": GREY, "retain": BLUE, "ablate": RED}
    for j, c in enumerate(conds):
        for i, sp in enumerate(splits):
            v = phase0[f"{c}/{sp}"]
            lo, hi = v["seed0_wilson95"]
            x = i + (j - 1) * w
            a.bar(x, v["seed_values"][0], w * 0.92, color=cc3[c], label=c if i == 0 else None)
            a.errorbar(x, v["seed_values"][0], yerr=[[v["seed_values"][0] - lo], [hi - v["seed_values"][0]]], color="k", lw=0.8, capsize=1.5)
            if c != "intact":
                a.scatter([x] * 2, v["seed_values"][1:], s=9, color="k", zorder=3, label="seeds 1, 2" if (i == 0 and c == "retain") else None)
    a.axhline(0.5, color="k", lw=0.5, ls=":")
    a.set_xticks(range(3)); a.set_xticklabels(["Items", "Families", "Nonwords"]); a.set_ylim(0, 1.08)
    a.set_ylabel("first-token accuracy"); a.set_title("Rank-2 MVS, layer 22 (n=256/split)"); a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=4, fontsize=6.5)
    panel(a, "A")
    a = ax[0, 1]
    ks = sorted(e_native)
    a.plot(ks, [e_native[k]["num_orig"] for k in ks], "-o", color=RED, ms=3, label="native top-$k$ (|Δ| rank)")
    a.plot(ks, [e_act[k]["num_orig"] for k in ks], "-o", color=GREY, ms=3, label="activation-only top-$k$")
    for name, col in (("random", BLUE), ("rotated_top", VIOLET), ("alignmatched", AQUA)):
        kk = sorted(e_ctrl[name])
        a.plot(kk, [e_ctrl[name][k]["mean"] for k in kk], "-s", color=col, ms=3, label=name.replace("_", " "))
        a.fill_between(kk, [e_ctrl[name][k]["lo"] for k in kk], [e_ctrl[name][k]["hi"] for k in kk], color=col, alpha=0.15, lw=0)
    a.set_xscale("log"); a.set_xlabel("selected units $k$ (of 49,152 in layers 19–22)"); a.set_ylabel("$E_{gap}$ (ablation)")
    a.set_title("Causal effect of ablating selected units"); a.legend(loc="upper left")
    panel(a, "B")
    a = ax[1, 0]
    vals = [nat["top1%"], haar["top1%"]["mean"], shuf["top1%"]["mean"], fam["b_shuffled_labels_dc"]["share_heldout"]["mean"], fam["c_random_directions_true"]["share_heldout"]["mean"]]
    cols = [RED, GREY, GREY, ORANGE, ORANGE]
    a.bar(range(5), vals, color=cols, width=0.7)
    a.errorbar([1], [haar["top1%"]["mean"]], yerr=[[haar["top1%"]["mean"] - haar["top1%"]["min"]], [haar["top1%"]["max"] - haar["top1%"]["mean"]]], color="k", capsize=2, lw=0.8)
    for i, v in enumerate(vals):
        a.text(i, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    a.set_xticks(range(5)); a.set_xticklabels(["native\n$d_c$", "true Haar\nrotation", "shuffled\nalignment", "shuffled\nlabels*", "random\ndirs*"], fontsize=6.5); a.set_ylim(0, 0.6); a.text(0.99, 0.97, "* held-out (Stage 0)", transform=a.transAxes, ha="right", va="top", fontsize=6.5)
    a.set_ylabel("share of $\\sum|\\Delta_j|$ in top 1% of units"); a.set_title("Concentration of the verdict write (not causal)")
    panel(a, "C")
    a = ax[1, 1]
    kk = sorted(s3)
    a.plot(kk, [s3[k]["native_frac"] for k in kk], "-o", color=RED, ms=3, label="native top-$k$")
    a.plot(kk, [s3[k]["haar_mean"] for k in kk], "-s", color=GREY, ms=3, label="Haar-rotated top-$k$")
    a.plot(kk, [s3[k]["rand_max"] for k in kk], "--", color=BLUE, lw=1, label="random $k$ (max of 20)")
    a.axhline(1, color="k", lw=0.5, ls=":")
    a.set_xscale("log"); a.set_xlabel("selected units $k$"); a.set_ylabel("fraction of held-out class difference\nreconstructed (signed)")
    a.set_title("Signed reconstruction (held-out)"); a.legend(loc="center left", bbox_to_anchor=(0.02, 0.33))
    panel(a, "D")
    fig.tight_layout()
    save(fig, "logical_subspaces")

    fig, ax = plt.subplots(2, 2, figsize=(7.4, 6.0))
    a = ax[0, 0]
    f0 = fmt_tab["num_orig"]
    x = np.arange(3); w = 0.2
    a.bar(x - 1.5 * w, f0["ablate"]["acc"], w, color=RED, label="accuracy (argmax)")
    a.bar(x - 0.5 * w, f0["ablate"]["best_threshold_acc"], w, color=VIOLET, label="best-threshold accuracy")
    a.bar(x + 0.5 * w, f0["ablate"]["auc"], w, color=AQUA, label="margin AUC")
    a.bar(x + 1.5 * w, f0["ablate"]["pred_first_label_frac"], w, color=GREY, label="fraction answered \"1\"")
    a.axhline(f0["intact"]["acc"], color="k", lw=0.6, ls=":"); 
    a.set_xticks(x); a.set_xticklabels([f"ablate, seed {s}" for s in range(3)]); a.set_ylim(0, 1.3)
    a.set_title("Ablation shifts the answer, not the ranking\n(768 items, original 1/2 labels)"); a.legend(loc="upper center", ncol=2, fontsize=6)
    panel(a, "A")
    a = ax[0, 1]
    x = np.arange(5)
    a.bar(x - 0.2, [fmt_tab[f]["intact"]["acc"] for f in fmts], 0.4, color=GREY, label="intact")
    a.bar(x + 0.2, [np.mean(fmt_tab[f]["retain"]["acc"]) for f in fmts], 0.4, color=BLUE, label="retained (mean of 3 seeds)")
    a.scatter(np.repeat(x + 0.2, 3), np.concatenate([fmt_tab[f]["retain"]["acc"] for f in fmts]), s=6, color="k", zorder=3)
    a.set_xticks(x); a.set_xticklabels(["1/2\n(trained)", "2/1\n(reversed)", "A/B", "B/A", "Yes/No"], fontsize=7)
    a.set_xlabel("answer-label format of the instruction"); a.set_ylabel("semantic accuracy"); a.set_ylim(0, 1.3)
    a.set_title("Retention is bound to the trained 1/2 output"); a.legend(loc="upper right", ncol=2, fontsize=6.5)
    panel(a, "B")
    a = ax[1, 0]
    names = [("logic\n(1/2)", f0), ("language\nlocalizer", ctrl_tab["language_localizer"]), ("PrOntoQA", ctrl_tab["prontoqa"]), ("MMLU\nbinary", ctrl_tab["mmlu_binary"])]
    x = np.arange(4); w = 0.2
    a.bar(x - 1.5 * w, [d["intact"]["acc"] for _, d in names], w, color=GREY, label="intact acc")
    a.bar(x - 0.5 * w, [np.mean(d["ablate"]["acc"]) for _, d in names], w, color=RED, label="ablated acc")
    a.bar(x + 0.5 * w, [d["intact"]["auc"] for _, d in names], w, color="#b9d6f5", label="intact AUC")
    a.bar(x + 1.5 * w, [np.mean(d["ablate"]["auc"]) for _, d in names], w, color=AQUA, label="ablated AUC")
    a.set_xticks(x); a.set_xticklabels([n for n, _ in names], fontsize=7); a.set_ylim(0, 1.25); a.set_ylabel("mean over 3 seeds")
    a.set_title("Same subspace ablation on non-logic tasks"); a.legend(ncol=2, loc="upper center", fontsize=6)
    panel(a, "C")
    a = ax[1, 1]
    keys = [("mvs_s0/all", "MVS s0", BLUE), ("mvs_s1/all", "MVS s1", BLUE), ("mvs_s2/all", "MVS s2", BLUE), ("consensus/all", "consensus\nrank-1", VIOLET),
            ("s0_specific/all", "seed-spec.\ns0", GREY), ("complement_s0/all", "compl.\ns0", ORANGE), ("rand_gauss/all", "random\nmax", GREY)]
    vals = [transplant.get(k, np.nan) for k, _, _ in keys]
    a.bar(range(len(keys)), vals, color=[c for *_, c in keys], width=0.7)
    for i, v in enumerate(vals):
        a.text(i, v + 0.01, f"{v:.3f}" if v < 0.01 else f"{v:.2f}", ha="center", fontsize=6.5)
    a.set_xticks(range(len(keys))); a.set_xticklabels([n for _, n, _ in keys], fontsize=6)
    a.set_ylabel("transfer (fraction of gap)"); a.set_title("Swapping coordinates between matched items\n(896 trials, all positions)"); a.set_ylim(0, 0.85)
    panel(a, "D")
    fig.tight_layout()
    save(fig, "verdict_channel")


# ============================================================ Study III: weight-space robustness
WR_STYLE = {"font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.8,
            "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.7, "xtick.major.width": 0.7, "ytick.major.width": 0.7, "pdf.fonttype": 42, "ps.fonttype": 42,
            "savefig.dpi": 300, "figure.dpi": 150, "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.5, "axes.axisbelow": True}
C = {"base": "#000000", "astra": "#D55E00", "det": "#0072B2", "rand": "#8c8c8c", "bb": "#009E73", "gen": "#56B4E9", "ft": "#CC79A7", "neg": "#B8860B"}
R = S = L = FU = RP = None


def panel_tag(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="right")


def dot_rows(ax, rows, x_key_list=("0.025", "0.05"), xlabel="Δ robust accuracy vs unedited (pp)"):
    """rows: list of (label, {eps: (mean, lo, hi)} , color, kwargs)"""
    n = len(rows)
    for i, (t, vals, col, kw) in enumerate(rows):
        y = n - 1 - i
        for j, e in enumerate(x_key_list):
            if e not in vals or vals[e] is None: continue
            m, lo, hi = vals[e]; yy = y + (0.14 if j == 0 else -0.14); filled = (j == 1)
            if lo is not None: ax.plot([lo, hi], [yy, yy], color=col, lw=1.0, solid_capstyle="butt", zorder=2)
            ax.scatter(m, yy, s=24, marker="o" if not kw.get("sq") else "s", facecolor=col if filled else "white", edgecolor=col, linewidths=1.0, zorder=3)
    ax.set_yticks(range(n)); ax.set_yticklabels([r[0] for r in rows][::-1]); ax.axvline(0, color="#555", lw=0.7); ax.set_xlabel(xlabel); ax.set_ylim(-0.6, n - 0.4)


def fig2():
    fig = plt.figure(figsize=(7.4, 6.4)); gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.78); a, b, c, d = [fig.add_subplot(gs[i // 2, i % 2]) for i in range(4)]
    W = S["weight_access_ablation_stage1"]
    rows = [("A: diagnostics only", {e: (W["A"]["val_strong_delta_pp"][f"rob_{e}"], None, None) for e in ("0.025", "0.05")}, C["astra"], {}), ("B: weights only", {e: (W["B"]["val_strong_delta_pp"][f"rob_{e}"], None, None) for e in ("0.025", "0.05")}, C["astra"], {}),
            ("C: weights + diagnostics", {e: (W["C"]["val_strong_delta_pp"][f"rob_{e}"], None, None) for e in ("0.025", "0.05")}, C["astra"], {}), ("H: heuristic (no LLM)", {e: (W["H"]["val_strong_delta_pp"][f"rob_{e}"], None, None) for e in ("0.025", "0.05")}, C["det"], {"sq": 1})]
    dot_rows(a, rows); a.set_title("Small CNN — tool use, 4 dev evals\nVAL strong, selected on val (optimistic), n=1", loc="left"); a.set_xlim(-0.3, 3.2)
    iw = S["in_context_tool_free"]; al = iw["alpha_matched_all_conv1_smoothing_local"]
    rows = [("Astra, real weights\n(blend 0.2)", {e: (iw["real_weights"]["val_strong_delta_pp"][f"rob_{e}"], None, None) for e in ("0.025", "0.05")}, C["astra"], {}), ("local all-conv1 smoothing\nα=0.05 (matched)", {e: (al["alpha_0.05"]["d_rob_pp"][e], None, None) for e in ("0.025", "0.05")}, C["gen"], {"sq": 1}),
            ("Astra, shuffled weights\n(blend 0.12)", {e: (iw["shuffled_weights"]["val_strong_delta_pp"][f"rob_{e}"], None, None) for e in ("0.025", "0.05")}, C["astra"], {}), ("local all-conv1 smoothing\nα=0.03 (matched)", {e: (al["alpha_0.03"]["d_rob_pp"][e], None, None) for e in ("0.025", "0.05")}, C["gen"], {"sq": 1}), ("Astra, no weights", {}, C["astra"], {})]
    dot_rows(b, rows); b.set_title("Small CNN — in-context, tool-free, one answer\nVAL strong, n=1 per row", loc="left"); b.set_xlim(-0.3, 1.3)
    b.annotate("abstained (identity edit)", xy=(0.02, 0.0), xycoords=("axes fraction", "data"), fontsize=6.3, color="#555", va="center")
    Sx = L["astra_sessions_p1"]["sessions"]; ref = L["generic_references_standard_val"]
    def sess(c): s = Sx[c]; return {e: (s["val_standard_delta_pp"][e], s["val_standard_ci95_pp"][e][0], s["val_standard_ci95_pp"][e][1]) for e in ("0.025", "0.05")}
    def refd(k): r = ref[k]; return {"0.025": (r["d_rob025_pp"], *r["d_rob025_ci95"]), "0.05": (r["d_rob05_pp"], *r["d_rob05_ci95"])}
    rows = [("B: weights only", sess("B"), C["astra"], {}), ("A: diagnostics only", sess("A"), C["astra"], {}), ("C: weights + diagnostics", sess("C"), C["astra"], {}), ("D: architecture only", sess("D"), C["astra"], {}),
            ("all-conv1 smoothing α=0.05", refd("smooth_conv1_all_a0.05"), C["gen"], {"sq": 1}), ("all-conv1 smoothing α=0.10", refd("smooth_conv1_all_a0.10"), C["gen"], {"sq": 1})]
    dot_rows(c, rows); c.set_title("Large CNN — Track B one-shot, no eval feedback\nVAL standard PGD, 95% paired CI, n=1 per condition", loc="left"); c.set_xlim(-1.0, 3.2)
    # (d) Track A label accuracy rob@0.025
    T = R["track_a"]; items = [("real wts\nrun 1", T["p1"]["real"]["rob025"]["label_acc"], C["astra"]), ("real wts\nrun 2", T["p2_replicate"]["real"]["rob025"]["acc"], C["astra"]), ("shuffled\nrun 1", T["p1"]["shuffled"]["rob025"]["label_acc"], "#e8a070"),
        ("no wts\nrun 1", T["p1"]["noweights"]["rob025"]["label_acc"], "#7a7a7a"), ("no wts\nrun 2", T["p2_replicate"]["noweights"]["rob025"]["acc"], "#7a7a7a"), ("GBM on\nweights", T["baselines_loco_weight_gbm_rob025"]["label_acc"], C["det"]), ("always\n'same'", T["baselines_zero_rob025"]["label_acc"], "#bbbbbb")]
    d.bar(range(len(items)), [i[1] for i in items], color=[i[2] for i in items], width=0.68); d.axhline(1 / 3, color="#555", lw=0.7, ls="--", label="chance (balanced 9/9/9)"); d.legend(frameon=False, loc="upper right", fontsize=6.2)
    for i, v in enumerate([i[1] for i in items]): d.text(i, v + 0.012, f"{v:.2f}", ha="center", fontsize=6.3)
    d.set_xticks(range(len(items))); d.set_xticklabels([i[0].replace("\n", " ") for i in items], fontsize=6.0, rotation=40, ha="right"); d.set_ylim(0, 0.85); d.set_ylabel("3-class label accuracy, robust ε=0.025"); d.grid(axis="x", visible=False)
    d.set_title("Track A — predicting edit effects (27 items, ckpt 0)\nVAL ground truth; 1 item = 0.037; not significant", loc="left")
    for ax, t in zip((a, b, c, d), "abcd"): panel_tag(ax, t)
    h = [Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="#444", label="ε = 0.025"), Line2D([], [], marker="o", ls="", color="#444", label="ε = 0.05")]
    a.legend(handles=h, loc="center right", frameon=False, handletextpad=0.2)
    fig.text(0.5, 0.005, "Orange = Astra; blue = deterministic heuristic; light blue = matched deterministic smoothing control. The real-vs-shuffled difference in (b) is reproduced by deterministic smoothing at the matching strength; weights-only (B) is not better than diagnostics-only (A) or architecture-only (D) at ε=0.025 (c).", ha="center", va="top", fontsize=6, color="#444", wrap=True)
    save(fig, "weight_access_controls")


def fig3():
    fig = plt.figure(figsize=(7.4, 6.2)); gs = fig.add_gridspec(2, 3, height_ratios=[1.9, 1.0], hspace=0.5, wspace=0.12); axs = [fig.add_subplot(gs[0, i]) for i in range(3)]; low = fig.add_subplot(gs[1, :])
    names = [("B_exact_a0.06", "Astra B (16 filters)", C["astra"]), ("hf_abs_top16_a0.06", "top-16 abs. HF energy", C["det"]), ("hf_rel_top16_a0.06", "top-16 rel. HF energy", C["det"]), ("hf_rel_top32_a0.06", "top-32 rel. HF energy", C["det"]), ("all64_a0.05", "all 64, α=0.05", C["gen"]), ("all64_a0.1", "all 64, α=0.10", C["gen"])]
    y = 0; plan = []
    for grp, src, nm in (("seed 0 · post hoc", FU["edits"], names), ("seed 1 · PROSPECTIVE", RP["edits"], [x for x in names if x[0] != "B_exact_a0.06"])):
        plan.append(("hdr", grp, y)); y += 1
        for n, t, col in nm:
            key = n if n in src else n.replace("_a0.1", "_a0.10"); plan.append(("pt", (src, key, t, col), y)); y += 1
        plan.append(("rand", grp, y)); y += 1
        if "seed 1" in grp: plan.append(("rand32", grp, y)); y += 1
        y += 0.6
    total = y
    for ax, (ek, ttl) in zip(axs, (("0.05", "ε = 0.05"), ("0.025", "ε = 0.025"), ("clean", "clean accuracy"))):
        for kind, info, yy in plan:
            yp = total - yy
            if kind == "hdr":
                if ax is axs[0]: ax.text(-0.02, yp, info, transform=ax.get_yaxis_transform(), ha="right", fontweight="bold", fontsize=7, va="center")
            elif kind == "pt":
                src, key, t, col = info; e = src[key][ek]; m, lo, hi = e["mean_pp"], e["ci95"][0], e["ci95"][1]
                ax.plot([lo, hi], [yp, yp], color=col, lw=1.3, zorder=2); ax.scatter(m, yp, color=col, s=24, zorder=3, marker="s" if col == C["det"] else ("D" if col == C["gen"] else "o"), edgecolors="white", linewidths=0.5)
                if ax is axs[0]: ax.text(-0.02, yp, t, transform=ax.get_yaxis_transform(), ha="right", fontsize=6.5, va="center", color="#222")
            elif kind in ("rand", "rand32"):
                if "seed 0" in info:
                    rs = FU["random_16_filters_alpha0.06_n100_seed0_attack"][{"0.05": "eps_0.05", "0.025": "eps_0.025", "clean": "clean"}[ek]]; m, sd, mx = rs["mean"], rs["sd"], rs["max"]; t = "random 16 (n=100)"
                else:
                    rm = RP["random_matched"]["16" if kind == "rand" else "32"]; k2 = {"0.05": "eps_0.05", "0.025": "eps_0.025", "clean": "clean"}[ek]
                    m, sd = rm[f"{k2}_mean"] if k2 != "clean" else rm["clean_mean"], rm[f"{k2}_sd"] if k2 != "clean" else rm["clean_sd"]; mx = rm.get(f"{k2}_max"); t = "random 16 (n=100)" if kind == "rand" else "random 32 (n=100)"
                ax.plot([m - sd, m + sd], [yp, yp], color=C["rand"], lw=2.4, solid_capstyle="butt", zorder=2); ax.scatter(m, yp, color=C["rand"], s=14, zorder=3)
                if mx is not None: ax.scatter(mx, yp, color=C["rand"], marker="|", s=40, zorder=3)
                if ax is axs[0]: ax.text(-0.02, yp, t, transform=ax.get_yaxis_transform(), ha="right", fontsize=6.5, va="center", color="#555")
        ax.axvline(0, color="#555", lw=0.7); ax.set_yticks([]); ax.set_title(ttl, fontsize=8); ax.set_xlabel("Δ vs unedited (pp)"); ax.set_ylim(0.2, total + 0.6); ax.grid(axis="y", visible=False)
    # small CNN row
    m = S["mechanism_study"]; e3 = m["conv1_selection_vs_global_standard_val"]; rk = e3["rankings"]
    items = [("all 16 filters", e3["all16"]["d_rob_pp"], C["gen"], "D"), ("top-6 by rel. activation shift", rk["rel_shift (Astra's diagnostic)"]["top6"]["d_rob_pp"], C["det"], "s"), ("top-6 by high-freq. ratio", rk["high_freq_ratio"]["top6"]["d_rob_pp"], C["det"], "s"),
             ("top-6 by filter L2", rk["filter_l2"]["top6"]["d_rob_pp"], C["det"], "s"), ("bottom-6 by rel. shift", rk["rel_shift (Astra's diagnostic)"]["bottom6"]["d_rob_pp"], C["neg"], "v"), ("bottom-6 by high-freq. ratio", rk["high_freq_ratio"]["bottom6"]["d_rob_pp"], C["neg"], "v")]
    n = len(items) + 1
    for i, (t, v, col, mk) in enumerate(items):
        yy = n - 1 - i
        for e, off, fill in (("0.025", 0.14, False), ("0.05", -0.14, True)): low.scatter(v[e], yy + off, s=22, marker=mk, facecolor=col if fill else "white", edgecolor=col, linewidths=1.0, zorder=3)
    yy = 0; sd_ = m["channel_selection"]["random_six_0.05_mean_sd"]; low.plot([sd_[0] - sd_[1], sd_[0] + sd_[1]], [yy - 0.14] * 2, color=C["rand"], lw=2.4, solid_capstyle="butt"); low.scatter(sd_[0], yy - 0.14, color=C["rand"], s=14, zorder=3)
    s25 = m["channel_selection"]["random_six_0.025_mean_sd"]; low.plot([s25[0] - s25[1], s25[0] + s25[1]], [yy + 0.14] * 2, color=C["rand"], lw=2.4, solid_capstyle="butt"); low.scatter(s25[0], yy + 0.14, color="white", edgecolor=C["rand"], s=14, zorder=3)
    low.set_yticks(range(n)); low.set_yticklabels(["random 6 of 16 (mean ± sd, n=100, α=.15)"] + [i[0] for i in items][::-1]); low.axvline(0, color="#555", lw=0.7); low.set_xlabel("Δ robust accuracy vs unedited (pp)"); low.grid(axis="y", visible=False)
    low.set_title("Small CNN (16.9K), seed 0 — α=0.15, VALIDATION, standard PGD, one checkpoint, no CIs", loc="left", fontsize=7.4)
    h = [Line2D([], [], marker="o", ls="", markerfacecolor="white", markeredgecolor="#444", label="ε = 0.025"), Line2D([], [], marker="o", ls="", color="#444", label="ε = 0.05")]; low.legend(handles=h, loc="lower right", frameon=False)
    for ax, t in zip(axs + [low], "abcd"): panel_tag(ax, t)
    fig.text(0.5, 0.0, "(a–c) Strong PGD, validation split, mean of 5 attack seeds; bars = 95% paired bootstrap CI; grey = random same-size selections (thick bar ±1 sd, dot mean). (d) selecting 6 of 16 small-CNN filters is not better than smoothing all 16. Large CNN: selective smoothing (blue squares) beats all-filter smoothing (light-blue diamonds) and random same-size selections at ε=0.05 on both checkpoints, but all-filter smoothing is best at ε=0.025. "
             "Short vertical tick = maximum of random draws. Seed-1 criteria were fixed before evaluation (hf_abs16 and hf_rel16 met all three; hf_rel32 missed the random-draw criterion, 6/100 ≥ edit).", ha="center", va="top", fontsize=6, color="#444", wrap=True)
    save(fig, "selective_smoothing_replication")


def robustness_figures():
    global R, S, L, FU, RP
    R = load("weight_space_robustness")
    S, L = R["small_cnn_seed0"], R["large_cnn"]
    FU, RP = L["followup_seed0_posthoc"], L["replication_seed1_prospective"]
    fig2()
    fig3()


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    for style, draw in ((SP_STYLE, soft_prompt_figures), (LS_STYLE, logical_subspace_figures), (WR_STYLE, robustness_figures)):
        with plt.rc_context(style):
            draw()

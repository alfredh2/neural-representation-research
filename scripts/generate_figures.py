"""Draw the six report figures from results/*.json into figures/ (vector PDF + 300-dpi PNG). No model, data or API access.
  python scripts/generate_figures.py"""
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
FIG = REPO / "figures"
load = lambda name: json.load(open(REPO / "results" / f"{name}.json"))

# Okabe-Ito (colorblind-safe), used with fixed meanings across figures
BLUE, VERM, SKY, GREEN, ORANGE, PURPLE = "#0072B2", "#D55E00", "#56B4E9", "#009E73", "#E69F00", "#CC79A7"
GREY, LGREY, INK = "#8C8C8C", "#C8C8C8", "#222222"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Nimbus Sans", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Nimbus Sans", "mathtext.it": "Nimbus Sans:italic", "mathtext.bf": "Nimbus Sans:bold",
    "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6, "axes.edgecolor": "#444444",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.titlelocation": "left", "axes.titlepad": 4, "legend.frameon": False, "legend.handlelength": 1.4,
    "errorbar.capsize": 2, "lines.linewidth": 1.2, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
})


def save(fig, name):
    """Letter every panel (ax.letter) at the top-left extent of its column and row, then write PDF + PNG."""
    fig.canvas.draw()
    inv, r = fig.transFigure.inverted(), fig.canvas.get_renderer()
    axes = [ax for ax in fig.axes if getattr(ax, "letter", None)]
    bb = {ax: ax.get_tightbbox(r).transformed(inv) for ax in axes}
    col = lambda ax: [o for o in axes if abs(o.get_position().x0 - ax.get_position().x0) < 0.05]
    row = lambda ax: [o for o in axes if abs(o.get_position().y1 - ax.get_position().y1) < 0.05]
    for ax in axes:
        fig.text(min(bb[o].x0 for o in col(ax)), max(bb[o].y1 for o in row(ax)), ax.letter, fontsize=10, fontweight="bold", ha="left", va="bottom")
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("saved", name)


def letter(axes, letters="ABCDEF"):
    for ax, s in zip(axes, letters):
        ax.letter = s


def ci_err(m, ci):
    m, ci = np.asarray(m, float), np.asarray(ci, float).reshape(-1, 2)
    return np.vstack([m - ci[:, 0], ci[:, 1] - m])


def top_legend(ax, ncol=2, **k):
    """Legend inside the top of a bar panel; the y-axis is extended above 1 to make room."""
    ax.set_ylim(0, k.pop("top", 1.3))
    ax.set_yticks(np.linspace(0, 1, 6))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=ncol, columnspacing=0.9, handletextpad=0.4, **k)


def hgrid(ax):
    ax.yaxis.grid(True, color="#E5E5E5", lw=0.5)
    ax.set_axisbelow(True)


# ============================================================ Study I: soft-prompt verbalization
def soft_prompt_fidelity(R):
    B, V = R["behaviour_benchmark_small_vocab"], R["large_vocab_novel_words_N1024"]["conditions"]
    Ns = [64, 128, 256, 512, 1024]
    t = [B["by_N"][str(n)] for n in Ns]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.45), layout="constrained", gridspec_kw={"width_ratios": [1.15, 1]})
    x = np.arange(len(Ns))
    for key, ci, lab, c, mk, dx in (("soft_prompt", "soft_ci", "Soft prompt", BLUE, "o", -0.05), ("desc_1sample", "desc_ci", "Frontier description", VERM, "s", 0.05)):
        m = [r[key] for r in t]
        a.errorbar(x + dx, m, yerr=ci_err(m, [r[ci] for r in t]), color=c, marker=mk, ms=4, elinewidth=0.9, label=lab)
    a.set(xticks=x, xticklabels=Ns, ylim=(0.7, 1.0), xlabel="Training pairs $N$", ylabel="Agreement with target", title="Learned behaviours")
    hgrid(a)
    a.legend(loc="lower right")
    rows = [("soft_prompt_8fit_mean", "Soft prompt", BLUE), ("program_raw1024_told_new", "Program\n(informed)", VERM),
            ("short_prose_1024", "Short prose", VERM), ("true_instruction", "True\ninstruction", GREY)]
    m = [V[k]["mean"] for k, _, _ in rows]
    for i, (k, _, c) in enumerate(rows):
        b.errorbar(i, m[i], yerr=ci_err([m[i]], [V[k]["ci95_over_13_behaviours"]]), color=c, marker="o", ms=5, elinewidth=1.1)
        b.text(i + 0.12, m[i], f"{100 * m[i]:.1f}%", va="center", fontsize=7.5)
    b.set(xticks=range(4), xticklabels=[r[1] for r in rows], xlim=(-0.5, 3.7), ylim=(0.6, 1.0), ylabel="Agreement (novel words)", title="Novel vocabulary, $N$ = 1024")
    hgrid(b)
    letter((a, b))
    save(fig, "soft_prompt_fidelity")


def soft_prompt_verbalization(R):
    d = R["decoders"]["views_canonical_retrieval_ckpt (HEADLINE: 97/13/0)"]["splits"]
    splits = [("train_seen", "Seen\nprompts"), ("val", "New\nfunctions"), ("heldout_seed", "New optim.\nseeds"), ("heldout_param", "New\nparameters")]
    fig, a = plt.subplots(figsize=(4.4, 2.5), layout="constrained")
    x, w = np.arange(4), 0.36
    for j, (k, lab, c) in enumerate((("family", "Family recognized", SKY), ("exact", "Exact rule recovered", BLUE))):
        n = [d[s]["n_rows"] for s, _ in splits]
        kk = [d[s][f"{k}_k"] for s, _ in splits]
        p = np.array(kk) / np.array(n)
        ci = np.clip([d[s][f"{k}_wilson95"] for s, _ in splits], 0, 1)
        xs = x + (j - 0.5) * w
        a.bar(xs, p, w * 0.94, color=c, label=lab, yerr=ci_err(p, ci), error_kw={"elinewidth": 0.8, "ecolor": INK})
        for xx, k_, n_, hi in zip(xs, kk, n, ci[:, 1]):
            a.text(xx, hi + 0.025, f"{k_}/{n_}", ha="center", va="bottom", fontsize=6.8)
    a.axhline(0.25, color=GREY, ls="--", lw=0.8)
    a.text(1.0, 0.25, " family\n chance", transform=a.get_yaxis_transform(), va="center", fontsize=7, color="#555555")
    a.set(xticks=x, xticklabels=[s[1] for s in splits], ylim=(0, 1.15), yticks=np.linspace(0, 1, 6), ylabel="Fraction of prompts (n = 30 per split)")
    hgrid(a)
    a.legend(loc="upper right", ncol=2, bbox_to_anchor=(1, 1.04))
    save(fig, "soft_prompt_verbalization")


# ============================================================ Study II: logical subspaces
def logical_subspaces(R):
    P = R["mvs_rank2_layer22"]["accuracy"]
    N = R["native_concentration_consensus_logic"]
    floor = R["stage0_generic_floor_heldout_top1pct"]
    s3 = {int(k): v for k, v in R["signed_reconstruction_logic_heldout"].items()}
    E = R["causal_E_gap_logic"]
    fig, ax = plt.subplots(2, 2, figsize=(6.0, 4.6), layout="constrained")
    a = ax[0, 0]
    w, cols = 0.26, {"intact": GREY, "retain": BLUE, "ablate": VERM}
    for j, (c, lab) in enumerate((("intact", "Intact"), ("retain", "Retain"), ("ablate", "Ablate"))):
        for i, sp in enumerate(("items", "families", "nonwords")):
            v = P[f"{c}/{sp}"]
            m, xx = v["seed_values"][0], i + (j - 1) * w
            a.bar(xx, m, w * 0.92, color=cols[c], label=lab if i == 0 else None, yerr=ci_err([m], [v["seed0_wilson95"]]), error_kw={"elinewidth": 0.7})
            if c != "intact":
                a.scatter([xx] * 2, v["seed_values"][1:], s=7, color=INK, zorder=3, label="Seeds 1, 2" if (i, c) == (0, "retain") else None)
    a.axhline(0.5, color=GREY, ls=":", lw=0.8)
    a.set(xticks=range(3), xticklabels=["Items", "Families", "Nonwords"], ylabel="Accuracy", title="Rank-2 subspace, layer 22")
    h, lab = a.get_legend_handles_labels()
    top_legend(a, 4, handles=h[1:] + h[:1], labels=lab[1:] + lab[:1], top=1.17)
    a = ax[0, 1]
    nat = {int(k): v["num_orig"] for k, v in E["native_topk"].items()}
    act = {int(k): v["num_orig"] for k, v in E["activation_only_topk"].items()}
    a.plot(list(nat), list(nat.values()), "-o", color=BLUE, ms=3, label="Native top-$k$")
    a.plot(list(act), list(act.values()), "--o", color=GREY, ms=2.5, label="Activation-only")
    for f, c, lab in (("random", SKY, "Random"), ("rotated_top", PURPLE, "Rotated"), ("alignmatched", GREEN, "Alignment-matched")):
        e = {int(k): v for k, v in E["controls"][f].items()}
        k = sorted(e)
        a.plot(k, [e[i]["mean"] for i in k], "-", color=c, lw=1, label=lab)
        a.fill_between(k, [e[i]["lo"] for i in k], [e[i]["hi"] for i in k], color=c, alpha=0.18, lw=0)
    a.axhline(0, color=GREY, lw=0.5)
    a.set(xscale="log", xlabel="Ablated units $k$ (of 49,152)", ylabel="$E_{\\mathrm{gap}}$", title="Causal effect of unit ablation")
    a.legend(loc="upper left", fontsize=6.8, handlelength=1.2)
    a = ax[1, 0]
    nat_s, haar, shuf = N["native"]["top1%"], N["true_haar_n20"]["top1%"], N["shuffled_alignment"]["top1%"]
    vals = [nat_s, haar["mean"], shuf["mean"], floor["b_shuffled_labels_dc"]["share_heldout_mean"], floor["c_random_directions_true"]["share_heldout_mean"]]
    a.bar(range(5), vals, 0.66, color=[BLUE, GREY, GREY, LGREY, LGREY], hatch=[None, None, None, "////", "////"], edgecolor="white", lw=0)
    a.errorbar(1, haar["mean"], yerr=[[haar["mean"] - haar["min"]], [haar["max"] - haar["mean"]]], color=INK, elinewidth=0.8)
    for i, v in enumerate(vals):
        a.text(i, v + 0.012, f"{v:.2f}", ha="center", fontsize=7)
    a.set(xticks=range(5), xticklabels=["Native", "Haar\nrotation", "Shuffled\nalignment", "Shuffled\nlabels", "Random\ndirections"],
          ylim=(0, 0.58), ylabel="Share in top 1% of units", title="Concentration of the verdict write")
    a.legend(handles=[Patch(color=GREY, label="Training-prompt null"), Patch(facecolor=LGREY, hatch="////", edgecolor="white", label="Held-out null")],
             loc="upper right", fontsize=6.8)
    a = ax[1, 1]
    k = sorted(s3)
    a.plot(k, [s3[i]["native_frac"] for i in k], "-o", color=BLUE, ms=3, label="Native top-$k$")
    a.plot(k, [s3[i]["haar_mean"] for i in k], "--s", color=GREY, ms=2.5, label="Haar-rotated top-$k$")
    a.plot(k, [s3[i]["rand_max"] for i in k], ":", color=SKY, lw=1.3, label="Random $k$ (max of 20)")
    a.axhline(1, color=GREY, ls=":", lw=0.6)
    a.set(xscale="log", xlabel="Selected units $k$", ylabel="Class difference reconstructed", title="Signed reconstruction (held-out)")
    a.legend(loc="center left", bbox_to_anchor=(0, 0.42))
    letter(ax.flat)
    save(fig, "logical_subspaces")


def verdict_channel(R):
    F, C = R["format_logit_controls_768_items_3_seeds"], R["language_identification_and_other_controls_n128"]
    T = R["transplantation_num_orig_896_trials_transfer"]
    f0 = F["num_orig"]
    fig, ax = plt.subplots(2, 2, figsize=(6.0, 4.8), layout="constrained")
    a = ax[0, 0]
    x, w = np.arange(3), 0.2
    for j, (k, lab, c) in enumerate((("acc", "Accuracy", VERM), ("best_threshold_acc", "Best-threshold acc.", ORANGE),
                                     ("auc", "Margin AUC", BLUE), ("pred_first_label_frac", "Fraction “1”", GREY))):
        a.bar(x + (j - 1.5) * w, f0["ablate"][k], w * 0.94, color=c, label=lab)
    a.axhline(f0["intact"]["acc"], color=INK, ls=":", lw=0.8)
    a.text(1.0, f0["intact"]["acc"], " intact", transform=a.get_yaxis_transform(), va="center", fontsize=6.8)
    a.set(xticks=x, xticklabels=[f"Seed {s}" for s in range(3)], ylabel="Value after ablation", title="Ablation shifts the answer, not the ranking")
    top_legend(a, 2, fontsize=6.8)
    a = ax[0, 1]
    fmts = ["num_orig", "num_rev", "ab_orig", "ab_rev", "yn"]
    x = np.arange(5)
    a.bar(x - 0.19, [F[f]["intact"]["acc"] for f in fmts], 0.38, color=GREY, label="Intact")
    a.bar(x + 0.19, [np.mean(F[f]["retain"]["acc"]) for f in fmts], 0.38, color=BLUE, label="Retain (3-seed mean)")
    a.scatter(np.repeat(x + 0.19, 3), np.concatenate([F[f]["retain"]["acc"] for f in fmts]), s=6, color=INK, zorder=3)
    a.set(xticks=x, xticklabels=["1/2\n(trained)", "2/1", "A/B", "B/A", "Yes/No"], ylabel="Semantic accuracy", title="Retention depends on trained labels")
    top_legend(a, 2, top=1.17)
    a = ax[1, 0]
    tasks = [("Logic", f0), ("Language\nID", C["language_localizer"]), ("PrOnto-\nQA", C["prontoqa"]), ("MMLU\nbinary", C["mmlu_binary"])]
    x, w = np.arange(4), 0.2
    for j, (cond, k, lab, c) in enumerate((("intact", "acc", "Intact acc.", LGREY), ("ablate", "acc", "Ablated acc.", VERM),
                                            ("intact", "auc", "Intact AUC", SKY), ("ablate", "auc", "Ablated AUC", BLUE))):
        a.bar(x + (j - 1.5) * w, [np.mean(d[cond][k]) for _, d in tasks], w * 0.94, color=c, label=lab)
    a.set(xticks=x, xticklabels=[t[0] for t in tasks], ylabel="Mean over 3 seeds", title="Same ablation on other tasks")
    top_legend(a, 2, fontsize=6.8)
    a = ax[1, 1]
    keys = [("mvs_s0/all", "Subspace, seed 0", BLUE), ("mvs_s1/all", "Subspace, seed 1", BLUE), ("mvs_s2/all", "Subspace, seed 2", BLUE),
            ("consensus/all", "Consensus rank-1", PURPLE), ("s0_specific/all", "Seed-0 specific", GREY), ("complement_s0/all", "Complement", ORANGE),
            ("rand_gauss/all", "Random (max)", LGREY)]
    v = [T[k] for k, _, _ in keys]
    y = np.arange(len(keys))[::-1]
    a.barh(y, v, 0.66, color=[c for *_, c in keys])
    for yy, val in zip(y, v):
        a.text(val + 0.012, yy, f"{val:.3f}" if val < 0.01 else f"{val:.2f}", va="center", fontsize=7)
    a.set(yticks=y, xlim=(0, 0.82), xlabel="Margin transferred", title="Coordinate swapping (896 pairs)")
    a.set_yticklabels([n for _, n, _ in keys])
    a.xaxis.grid(True, color="#E5E5E5", lw=0.5)
    a.set_axisbelow(True)
    for ax_ in ax.flat[:3]:
        hgrid(ax_)
    letter(ax.flat)
    save(fig, "verdict_channel")


# ============================================================ Study III: weight-space robustness
def forest(ax, rows, eps=("0.025", "0.05")):
    """rows: (label, {eps: (mean, lo, hi)}, colour, marker). Open marker = eps 0.025, filled = eps 0.05."""
    n = len(rows)
    for i, (_, vals, c, mk) in enumerate(rows):
        for j, e in enumerate(eps):
            if e not in vals:
                continue
            m, lo, hi = vals[e]
            y = n - 1 - i + (0.15 if j == 0 else -0.15) * (len(eps) > 1)
            if lo is not None:
                ax.plot([lo, hi], [y, y], color=c, lw=1, zorder=2)
            ax.scatter(m, y, s=20, marker=mk, facecolor=c if j == len(eps) - 1 else "white", edgecolor=c, lw=1, zorder=3)
    ax.set(yticks=range(n), ylim=(-0.6, n - 0.4))
    ax.set_yticklabels([r[0] for r in rows][::-1])
    ax.axvline(0, color=GREY, lw=0.6)
    ax.xaxis.grid(True, color="#E5E5E5", lw=0.5)
    ax.set_axisbelow(True)


def weight_access_controls(R):
    S, L = R["small_cnn_seed0"], R["large_cnn"]
    E = ("0.025", "0.05")
    pt = lambda d: {e: (d[e], None, None) for e in E}
    W = S["weight_access_ablation_stage1"]
    iw = S["in_context_tool_free"]
    al = iw["alpha_matched_all_conv1_smoothing_local"]
    Sx, ref = L["astra_sessions_p1"]["sessions"], L["generic_references_standard_val"]
    sess = lambda c: {e: (Sx[c]["val_standard_delta_pp"][e], *Sx[c]["val_standard_ci95_pp"][e]) for e in E}
    refd = lambda k: {"0.025": (ref[k]["d_rob025_pp"], *ref[k]["d_rob025_ci95"]), "0.05": (ref[k]["d_rob05_pp"], *ref[k]["d_rob05_ci95"])}
    fig, ax = plt.subplots(2, 2, figsize=(6.5, 4.6), layout="constrained")
    a, b, c, d = ax.flat
    forest(a, [(f"{k}: {lab}", pt({e: W[k]["val_strong_delta_pp"][f"rob_{e}"] for e in E}), col, mk) for k, lab, col, mk in (
        ("A", "diagnostics", VERM, "o"), ("B", "weights", VERM, "o"), ("C", "both", VERM, "o"), ("H", "heuristic, no LLM", BLUE, "s"))])
    a.set(xlim=(-0.3, 3.2), xlabel="Δ robust accuracy (pp)", title="Small CNN: tool use (strong PGD)")
    forest(b, [("Real weights", pt({e: iw["real_weights"]["val_strong_delta_pp"][f"rob_{e}"] for e in E}), VERM, "o"),
               ("Smoothing α = 0.05", pt(al["alpha_0.05"]["d_rob_pp"]), SKY, "D"),
               ("Shuffled weights", pt({e: iw["shuffled_weights"]["val_strong_delta_pp"][f"rob_{e}"] for e in E}), VERM, "o"),
               ("Smoothing α = 0.03", pt(al["alpha_0.03"]["d_rob_pp"]), SKY, "D"), ("No weights", {}, VERM, "o")])
    b.text(0.02, 0, "abstained", transform=b.get_yaxis_transform(), va="center", fontsize=7, color="#555555")
    b.set(xlim=(-0.3, 1.3), xlabel="Δ robust accuracy (pp)", title="Small CNN: tool-free (strong PGD)")
    forest(c, [("B: weights", sess("B"), VERM, "o"), ("A: diagnostics", sess("A"), VERM, "o"), ("C: both", sess("C"), VERM, "o"),
               ("D: architecture", sess("D"), VERM, "o"), ("All filters α = 0.05", refd("smooth_conv1_all_a0.05"), SKY, "D"),
               ("All filters α = 0.10", refd("smooth_conv1_all_a0.10"), SKY, "D")])
    c.set(xlim=(-1.0, 3.2), xlabel="Δ robust accuracy (pp)", title="Large CNN: one-shot (standard PGD)")
    T = R["track_a"]
    items = [("Real, run 1", T["p1"]["real"]["rob025"]["label_acc"], VERM), ("Real, run 2", T["p2_replicate"]["real"]["rob025"]["acc"], VERM),
             ("Shuffled", T["p1"]["shuffled"]["rob025"]["label_acc"], ORANGE), ("None, run 1", T["p1"]["noweights"]["rob025"]["label_acc"], GREY),
             ("None, run 2", T["p2_replicate"]["noweights"]["rob025"]["acc"], GREY), ("GBM", T["baselines_loco_weight_gbm_rob025"]["label_acc"], BLUE),
             ("Always same", T["baselines_zero_rob025"]["label_acc"], LGREY)]
    v = [i[1] for i in items]
    d.bar(range(len(items)), v, 0.66, color=[i[2] for i in items])
    for i, y in enumerate(v):
        d.text(i, y + 0.012, f"{y:.2f}", ha="center", fontsize=6.8)
    d.axhline(1 / 3, color=GREY, ls="--", lw=0.8)
    d.text(1.0, 1 / 3, " chance", transform=d.get_yaxis_transform(), va="center", fontsize=7, color="#555555")
    d.set(xticks=range(len(items)), ylim=(0, 0.8), ylabel="Label accuracy (27 edits)", title="Predicting edit effects (ε = 0.025)")
    d.set_xticklabels([i[0] for i in items], rotation=35, ha="right")
    hgrid(d)
    fig.legend(handles=[Line2D([], [], marker="o", ls="", color=VERM, label="Astra"), Line2D([], [], marker="s", ls="", color=BLUE, label="Heuristic"),
                        Line2D([], [], marker="D", ls="", color=SKY, label="Matched smoothing"),
                        Line2D([], [], marker="o", ls="", mfc="white", mec=INK, label="ε = 0.025"), Line2D([], [], marker="o", ls="", color=INK, label="ε = 0.05")],
               loc="outside lower center", ncol=5, columnspacing=1.2, handletextpad=0.3)
    letter(ax.flat)
    save(fig, "weight_access_controls")


def selective_smoothing_replication(R):
    L = R["large_cnn"]
    ck = [("Checkpoint 0 (exploratory)", L["followup_seed0_posthoc"]), ("Checkpoint 1 (prospective)", L["replication_seed1_prospective"])]
    edits = [("hf_abs_top16_a0.06", "Top-16 absolute HF", BLUE, "s"), ("hf_rel_top16_a0.06", "Top-16 relative HF", BLUE, "s"),
             ("hf_rel_top32_a0.06", "Top-32 relative HF", BLUE, "s"), ("all64_a0.05", "All 64, α = 0.05", SKY, "D"), ("all64_a0.1", "All 64, α = 0.10", SKY, "D")]
    labels = [e[1] for e in edits] + ["Random 16 (n = 100)", "Random 32 (n = 100)"]
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.5), sharex=True, sharey=True, layout="constrained")
    for ax, (title, D) in zip(axs, ck):
        n = len(labels)
        for i, (key, _, c, mk) in enumerate(edits):
            e = D["edits"].get(key) or D["edits"][key.replace("a0.1", "a0.10")]
            e = e["0.05"]
            ax.plot(e["ci95"], [n - 1 - i] * 2, color=c, lw=1.2, zorder=2)
            ax.scatter(e["mean_pp"], n - 1 - i, s=22, marker=mk, color=c, zorder=3)
        if "random_matched" in D:
            rnd = {"16": D["random_matched"]["16"], "32": D["random_matched"]["32"]}
            rnd = {k: (v["eps_0.05_mean"], v["eps_0.05_sd"], v["eps_0.05_max"]) for k, v in rnd.items()}
        else:
            r = D["random_16_filters_alpha0.06_n100_seed0_attack"]["eps_0.05"]
            rnd = {"16": (r["mean"], r["sd"], r["max"])}
        for i, k in enumerate(("16", "32")):
            y = 1 - i
            if k not in rnd:
                ax.text(0, y, "not run", ha="center", va="center", fontsize=7, color="#777777", bbox={"fc": "white", "ec": "none", "pad": 1})
                continue
            m, sd, mx = rnd[k]
            ax.plot([m - sd, m + sd], [y, y], color=LGREY, lw=4, solid_capstyle="butt", zorder=1)
            ax.scatter(m, y, s=12, color=GREY, zorder=3)
            ax.scatter(mx, y, s=40, marker="|", color=GREY, lw=1.2, zorder=3)
        ax.axvline(0, color=GREY, lw=0.6)
        ax.xaxis.grid(True, color="#E5E5E5", lw=0.5)
        ax.set_axisbelow(True)
        ax.set(title=title, xlabel="Δ robust accuracy at ε = 0.05 (pp)", yticks=range(n), ylim=(-0.6, n - 0.4))
    axs[0].set_yticklabels(labels[::-1])
    fig.legend(handles=[Line2D([], [], color=INK, lw=1.2, marker="s", ms=4, label="Edit, mean ± 95% paired CI"),
                           Line2D([], [], color=LGREY, lw=4, label="Random selections, mean ± SD"),
                           Line2D([], [], color=GREY, marker="|", ls="", ms=8, label="Random maximum")],
               loc="outside lower center", ncol=3)
    letter(axs)
    save(fig, "selective_smoothing_replication")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True)
    sp, ls, wr = load("soft_prompt_verbalization"), load("logical_subspaces"), load("weight_space_robustness")
    soft_prompt_fidelity(sp)
    soft_prompt_verbalization(sp)
    verdict_channel(ls)
    logical_subspaces(ls)
    weight_access_controls(wr)
    selective_smoothing_replication(wr)

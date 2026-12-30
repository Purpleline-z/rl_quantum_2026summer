#!/usr/bin/env python3
"""Figures (PNG+PDF) and tables (CSV+LaTeX) for the write-up.  Numbers only: no prose.  Every value is read from raw/analysis files under results/ and the AL study results dir.
Output: paper_assets/.   Run: python make_paper_assets.py"""
import json, glob, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from summarize import load
from paired_analysis import paired

HERE = Path(__file__).resolve().parent; R = HERE / "results"; OUT = HERE / "paper_assets"; OUT.mkdir(exist_ok=True)
AL = HERE.parents[0] / "active_learning_studies" / "pair_disjoint_not_image_disjoint" / "results"
BASE = HERE.parents[0] / "active_learning_studies" / "classification_baselines" / "results"
rng = np.random.RandomState(0)

# ---- design parameters (reference palette, light surface) ----
INK, INK2, GRID, SURF = "#191919", "#666666", "#e6e6e6", "#ffffff"
BLUE, ORANGE, AQUA, YELLOW, GRAY = "#257de0", "#f47230", "#00b894", "#f2a600", "#8a8a8a"
BLUES = ["#a9cdf5", "#5ea3ea", "#1f63b5"]            # one hue, light -> dark: 30 / 100 / 300 epochs
LEVEL_BLUES = ["#c9def8", "#9ec4f1", "#6aa8ec", "#3a88e2", "#1f63b5"]   # label set 0 / +10 / +30 / +60 / full pool
plt.rcParams.update({"font.size": 8.5, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.facecolor": SURF, "figure.facecolor": SURF, "grid.color": GRID, "axes.grid": True, "axes.axisbelow": True, "grid.linewidth": .6,
                     "legend.frameon": False, "pdf.fonttype": 42, "font.family": "DejaVu Sans"})
STRAT = {"uncertainty": ("Uncertainty", BLUE, "o"), "core_set": ("Core-set", ORANGE, "s"), "cluster_margin_pairwise": ("Cluster-Margin", AQUA, "^"), "fisher_dopt": ("Fisher D-opt", YELLOW, "D")}
EP = {"30": "30 epochs (Justin original)", "100": "100 epochs", "300": "300 epochs (adjusted)"}


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=300, bbox_inches="tight"); fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight"); plt.close(fig); print("wrote", name)


def boot_ci(x):
    x = np.asarray(x, float); b = np.array([x[rng.randint(0, len(x), len(x))].mean() for _ in range(10000)]); return x.mean(), np.percentile(b, 2.5), np.percentile(b, 97.5)


# ============================================================ classifier data
RUNS = {"30": load(R / "discovery_bank", "bank"), "100": load(R / "discovery_bank_100ep", "bank"), "300": load(R / "discovery_bank_300ep", "bank")}
seeds = sorted({s for s, _ in RUNS["300"]})
rows = []
for e, runs in RUNS.items():
    for c in "ABC":
        for key, name in (("ideal_accuracy", "ideal_accuracy"), ("pref_auc", "pref_auc")):
            v = [runs[(s, c)][key] for s in seeds]; m, lo, hi = boot_ci(v)
            rows.append({"epochs": int(e), "condition": c, "metric": name, "mean": m, "ci_lo": lo, "ci_hi": hi, "sd": float(np.std(v, ddof=1)), "n_seeds": len(v)})
cls = pd.DataFrame(rows); cls.to_csv(OUT / "tab_classifier_means.csv", index=False)

fro = pd.read_csv(BASE / "relabeled_v18_frozen" / "metrics.csv"); fin = pd.read_csv(BASE / "relabeled_v18_finetune_all" / "metrics.csv")
bl = {"SimCLR + logreg": fro[(fro.extractor == "simclr_resnet18") & (fro["head"] == "logreg")], "ImageNet + logreg": fro[(fro.extractor == "imagenet_resnet18") & (fro["head"] == "logreg")],
      "fine-tuned SimCLR": fin[fin.extractor == "finetune_simclr_resnet18"], "fine-tuned ImageNet": fin[fin.extractor == "finetune_imagenet_resnet18"]}
blm = {k: float(v.set_index("seed").accuracy.loc[seeds].mean()) for k, v in bl.items()}

# ---- Fig 1: classifier A/B/C by recipe
fig, axs = plt.subplots(1, 2, figsize=(8.4, 3.0))
for ax, metric, ylab in ((axs[0], "ideal_accuracy", "ideal-image accuracy"), (axs[1], "pref_auc", "preference AUC")):
    w = .26
    for j, e in enumerate(("30", "100", "300")):
        for i, c in enumerate("ABC"):
            r = cls[(cls.epochs == int(e)) & (cls.condition == c) & (cls.metric == metric)].iloc[0]
            ax.bar(i + (j - 1) * (w + .02), r["mean"], w, color=BLUES[j], edgecolor="none", label=EP[e] if i == 0 else None, zorder=3)
            ax.errorbar(i + (j - 1) * (w + .02), r["mean"], yerr=[[r["mean"] - r.ci_lo], [r.ci_hi - r["mean"]]], color=INK, lw=.9, capsize=1.8, zorder=4)
    ax.set_xticks(range(3)); ax.set_xticklabels(["A: all human\npairwise", "B: no human\npairwise", "C: labels\nshuffled"]); ax.set_ylabel(ylab)
    ax.set_ylim(.4 if metric == "ideal_accuracy" else .75, 1.0 if metric == "ideal_accuracy" else 1.0)
    if metric == "ideal_accuracy":
        nudge = {"ImageNet + logreg": .009, "fine-tuned ImageNet": -.009}
        for k, (name, v) in enumerate(blm.items()):
            ax.axhline(v, color=GRAY, lw=.8, ls=(0, (4, 3)), zorder=2); ax.text(2.62, v + nudge.get(name, 0), f"{name} ({v:.3f})", va="center", ha="left", fontsize=6.5, color=INK2, clip_on=False)
fig.legend(*axs[0].get_legend_handles_labels(), loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(.5, 1.0))
fig.text(.5, -.02, "Frozen-encoder Classifier2, 32 discovery seeds (mean, bootstrap 95% CI over seeds); dashed lines = other classifiers on the same splits", ha="center", fontsize=7, color=INK2)
fig.tight_layout(rect=(0, 0, 1, .93)); save(fig, "fig1_classifier_ABC_by_epochs")

# ---- Fig 1b: per-class accuracy, 300 epochs
fig, ax = plt.subplots(figsize=(4.8, 2.6)); classes = RUNS["300"][(seeds[0], "A")]["classes"]; w = .26
for j, (c, col) in enumerate(zip("ABC", (BLUE, ORANGE, AQUA))):
    pc = [np.mean([RUNS["300"][(s, c)]["per_class"][k]["accuracy"] for s in seeds]) for k in classes]
    ax.bar(np.arange(4) + (j - 1) * (w + .02), pc, w, color=col, label={"A": "A: all human pairwise", "B": "B: no human pairwise", "C": "C: labels shuffled"}[c], zorder=3)
ax.set_xticks(range(4)); ax.set_xticklabels(["1×1", "c(6×2)", "√13×√13", "HTR"]); ax.set_ylabel("per-class accuracy (mean of 32 seeds)"); ax.set_ylim(0, 1)
ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(.5, 1.18)); fig.tight_layout(); save(fig, "fig1b_per_class_300ep")

# ============================================================ AL
def al(d, kind): return pd.read_csv(AL / d / f"analysis_{kind}" / "paired_vs_random.csv"), pd.read_csv(AL / d / f"analysis_{kind}" / "aubc_and_labels_saved.csv")
ALR = {"30": "relabeled_v18_justin_frozen_al", "300": "relabeled_v18_justin_frozen_al_300ep"}


def curves(e, name):
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 4.9), sharex=True)
    for r, kind in enumerate(("sequential", "single")):
        pv, _ = al(ALR[e], kind)
        for c, (metric, lab) in enumerate((("ideal_accuracy", "ideal-image accuracy"), ("test_decisive_auc", "preference AUC (decisive test pairs)"))):
            ax = axs[r, c]; ax.axhline(0, color=INK2, lw=.9, zorder=2)
            for k, (s, (nm, col, mk)) in enumerate(STRAT.items()):
                d = pv[(pv.metric == metric) & (pv.strategy == s)].sort_values("budget"); x = d.budget.values + (k - 1.5) * 1.1
                ax.errorbar(x, d.diff_vs_random * 100, yerr=[(d.diff_vs_random - d.diff_lo) * 100, (d.diff_hi - d.diff_vs_random) * 100], color=col, marker=mk, ms=4.5, lw=1.4, capsize=1.5,
                            elinewidth=.8, mec=SURF, mew=.7, zorder=3 + k)
            ax.set_ylabel(f"{lab}\nminus Random (points)" if c == 0 else "Δ vs Random (points)"); ax.set_title(f"{kind}" if c == 0 else "", loc="left", fontsize=8, color=INK2)
            if r == 1: ax.set_xlabel("acquired judgments")
            ax.set_xticks([10, 20, 30, 40, 50, 60])
        axs[r, 1].set_title("", loc="left")
    axs[0, 0].set_title("sequential — ideal-image accuracy", loc="left", fontsize=8, color=INK2); axs[0, 1].set_title("sequential — preference AUC", loc="left", fontsize=8, color=INK2)
    axs[1, 0].set_title("single-shot — ideal-image accuracy", loc="left", fontsize=8, color=INK2); axs[1, 1].set_title("single-shot — preference AUC", loc="left", fontsize=8, color=INK2)
    h = [Line2D([0], [0], color=col, marker=mk, ms=5, lw=1.4, label=nm) for nm, col, mk in STRAT.values()]
    fig.legend(handles=h, loc="upper center", ncol=4, fontsize=7.5, bbox_to_anchor=(.5, 1.03))
    fig.text(.5, -.01, f"{EP[e]} frozen classifier; paired difference to the mean of 5 Random replicates, 32 seeds, bootstrap 95% CI (not multiplicity-adjusted)", ha="center", fontsize=7, color=INK2)
    fig.tight_layout(rect=(0, 0, 1, .97)); save(fig, name)


curves("300", "fig2_al_vs_random_300ep"); curves("30", "fig3_al_vs_random_30ep_original")

# ---- Fig 4: budget-averaged difference, forest plot, original vs adjusted
fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True)
ylab = []; ypos = 0
for c, (metric, lab) in enumerate((("ideal_accuracy", "ideal-image accuracy"), ("test_decisive_auc", "preference AUC"))):
    ax = axs[c]; ax.axvline(0, color=INK2, lw=.9); y = 0; yt = []; yl = []
    for kind in ("sequential", "single"):
        for s, (nm, col, mk) in STRAT.items():
            for e, (off, face, edge) in (("30", (.17, SURF, GRAY)), ("300", (-.17, BLUE, BLUE))):
                _, ab = al(ALR[e], kind); d = ab[(ab.metric == metric) & (ab.strategy == s)].iloc[0]
                ax.errorbar(d.aubc_diff_vs_random * 100, y + off, xerr=[[(d.aubc_diff_vs_random - d.aubc_lo) * 100], [(d.aubc_hi - d.aubc_diff_vs_random) * 100]], fmt="o", ms=4.8, mfc=face, mec=edge, color=edge, lw=1.1, capsize=1.5, zorder=3)
            yt.append(y); yl.append(f"{'seq.' if kind == 'sequential' else 'single'}  {nm}"); y += 1
        y += .5
    ax.set_yticks(yt); ax.set_yticklabels(yl); ax.invert_yaxis(); ax.set_xlabel(f"{lab}: Δ vs Random (points)", fontsize=8); ax.grid(axis="y", visible=False)
fig.legend(handles=[Line2D([0], [0], marker="o", ls="", mfc=SURF, mec=GRAY, color=GRAY, label="30 epochs (original)"), Line2D([0], [0], marker="o", ls="", color=BLUE, label="300 epochs (adjusted)")], loc="upper center", ncol=2, fontsize=7.5)
fig.text(.5, -.02, "mean over the six checkpoints (10-60 judgments) minus Random; paired, 32 seeds, bootstrap 95% CI", ha="center", fontsize=7, color=INK2)
fig.tight_layout(rect=(0, 0, 1, .94)); save(fig, "fig4_al_budget_average_30_vs_300")

# ============================================================ convergence figure
CR = {}
for f in glob.glob(str(R / "convergence_dev" / "seed*_level*_E*.json")):
    r = json.load(open(f)); CR[(r["seed"], r["level"], r["epochs"])] = r
LV = ["0", "10", "30", "60", "full_pool"]; LVN = {"0": "initial only", "10": "+10", "30": "+30", "60": "+60", "full_pool": "full pool"}; WT = {"pairwise": .60, "ideal": .25, "bad": .15}
Es = sorted({e for _, _, e in CR}); sd = sorted({s for s, _, _ in CR})
tot = lambda pe: sum(WT[k] * pe[k] for k in WT)
fig, axs = plt.subplots(1, 3, figsize=(7.4, 2.6))
ax = axs[0]
for e, col in zip(Es, ["#c9def8", "#9ec4f1", "#6aa8ec", "#3a88e2", "#1f63b5"]):
    cur = np.mean([[tot(p) for p in CR[(s, "full_pool", e)]["diagnostic"]["per_epoch"]] for s in sd], axis=0); ax.plot(np.arange(len(cur)), cur, color=col, lw=1.4, label=f"E = {e}")
ax.set_ylim(.25, .5); ax.set_xlabel("epoch (epoch 0 off-scale)"); ax.set_ylabel("fixed-sample training loss\n(full pool, mean of 3 dev seeds)"); ax.legend(fontsize=6.5, title="schedule length", title_fontsize=6.5)
ax = axs[1]
for lv, col in zip(LV, LEVEL_BLUES):
    ax.plot(Es, [np.mean([tot(CR[(s, lv, e)]["diagnostic"]["per_epoch"][-1]) for s in sd]) for e in Es], color=col, marker="o", ms=3.5, lw=1.4, label=LVN[lv])
ax.set_xticks(Es); ax.set_xlabel("epochs E (cosine period = E)"); ax.set_ylabel("final fixed-sample loss"); ax.legend(fontsize=6, title="labels revealed", title_fontsize=6, loc="upper right")
ax = axs[2]
for src, col, mk in (("pairwise", BLUE, "o"), ("ideal", ORANGE, "s"), ("bad", AQUA, "^")):
    v = [np.mean([CR[(s, lv, e)]["diagnostic"]["per_epoch"][-1][src] for s in sd for lv in LV]) for e in Es]; ax.plot(Es, np.array(v) / v[0], color=col, marker=mk, ms=3.8, lw=1.4, label=src)
ax.axhline(1, color=INK2, lw=.7); ax.set_xticks(Es); ax.set_xlabel("epochs E"); ax.set_ylabel("final loss relative to E = 30"); ax.legend(fontsize=6.5, title="loss source", title_fontsize=6.5)
fig.tight_layout(); save(fig, "fig5_convergence_dev_training_only")

# ============================================================ tables
def f1(x): return f"{x:.3f}"
tab = []
for e in ("30", "100", "300"):
    for c in "ABC":
        a = cls[(cls.epochs == int(e)) & (cls.condition == c) & (cls.metric == "ideal_accuracy")].iloc[0]; u = cls[(cls.epochs == int(e)) & (cls.condition == c) & (cls.metric == "pref_auc")].iloc[0]
        tab.append({"epochs": e, "condition": c, "ideal_acc": f"{a['mean']:.3f} [{a.ci_lo:.3f}, {a.ci_hi:.3f}]", "pref_auc": f"{u['mean']:.3f} [{u.ci_lo:.3f}, {u.ci_hi:.3f}]"})
t1 = pd.DataFrame(tab); t1.to_csv(OUT / "tab1_classifier.csv", index=False)
pr = []
for e in ("30", "100", "300"):
    for x, y in (("A", "B"), ("A", "C"), ("B", "C")):
        for key, nm in (("ideal_accuracy", "ideal_acc"), ("pref_auc", "pref_auc")):
            m, lo, hi, p, pos, neg = paired([RUNS[e][(s, x)][key] - RUNS[e][(s, y)][key] for s in seeds])
            pr.append({"epochs": e, "contrast": f"{x}-{y}", "endpoint": nm, "diff_points": round(m * 100, 1), "ci_lo": round(lo * 100, 1), "ci_hi": round(hi * 100, 1), "seeds_pos": pos, "seeds_neg": neg, "perm_p": round(p, 4)})
t2 = pd.DataFrame(pr); t2.to_csv(OUT / "tab2_classifier_paired_contrasts.csv", index=False)
al_rows = []
for e in ("30", "300"):
    for kind in ("sequential", "single"):
        _, ab = al(ALR[e], kind)
        for metric in ("ideal_accuracy", "test_decisive_auc"):
            for s, (nm, *_) in STRAT.items():
                d = ab[(ab.metric == metric) & (ab.strategy == s)].iloc[0]
                al_rows.append({"epochs": e, "design": kind, "metric": metric, "strategy": nm, "diff_vs_random_points": round(d.aubc_diff_vs_random * 100, 2), "ci_lo": round(d.aubc_lo * 100, 2), "ci_hi": round(d.aubc_hi * 100, 2), "holm_p": round(d.aubc_p_holm, 4)})
t3 = pd.DataFrame(al_rows); t3.to_csv(OUT / "tab3_al_budget_average.csv", index=False)


def tex(df, cap, label, path):
    cols = list(df.columns); body = " \\\\\n".join(" & ".join(str(v).replace("_", "\\_") for v in r) for r in df.values)
    path.write_text("\\begin{table}[t]\n\\centering\\small\n\\begin{tabular}{" + "l" * len(cols) + "}\n\\hline\n" + " & ".join(c.replace("_", "\\_") for c in cols) + " \\\\\n\\hline\n" + body + " \\\\\n\\hline\n\\end{tabular}\n"
                    f"\\caption{{{cap}}}\n\\label{{{label}}}\n\\end{{table}}\n")


tex(t1, "Frozen-encoder Classifier2 on 32 discovery seeds: mean [bootstrap 95\\% CI over seeds].", "tab:classifier", OUT / "tab1_classifier.tex")
tex(t2, "Paired differences (points $\\times$100) between conditions, 32 seeds; bootstrap 95\\% CI; sign-flip permutation p (not multiplicity-adjusted).", "tab:contrasts", OUT / "tab2_classifier_paired_contrasts.tex")
tex(t3, "Active learning: mean over the six checkpoints (10--60 judgments) minus Random (mean of 5 replicates), points $\\times$100; bootstrap 95\\% CI; Holm p over the four strategies.", "tab:al", OUT / "tab3_al_budget_average.tex")
print("done")

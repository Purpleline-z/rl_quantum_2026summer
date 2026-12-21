#!/usr/bin/env python3
"""Same seeds, same splits, same recipe: original v1.8 labels (results/oldlabels_v18_main) vs relabeled labels (results/relabeled_v18_main).
Per seed, gain over Random (mean of replicates 0 and 1) in preference-AUC area under the budget curve, old minus new; paired t-test over seeds, Holm over the four strategies."""
import json, glob, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
R = Path(__file__).resolve().parent / "results"; M = ("ideal_accuracy", "test_decisive_auc")
def load(d, metric):
    out = {}
    for f in glob.glob(str(R / d / "B_groups" / "sequential" / "seed*_*.json")):
        j = json.load(open(f))
        if "checkpoints" in j: out[(j["seed"], j["strategy"])] = np.mean([j["checkpoints"][str(b)][metric] for b in (10, 20, 30, 40, 50, 60)])
    return out
rows = []
for metric in M:
    o, n = load("oldlabels_v18_main", metric), load("relabeled_v18_main", metric); seeds = sorted({s for s, _ in o} & {s for s, _ in n})
    for st in ("uncertainty", "core_set", "cluster_margin_pairwise", "fisher_dopt"):
        g = lambda D, s: D[(s, st)] - (D[(s, "random")] + D[(s, "random_r1")]) / 2
        go, gn = np.array([g(o, s) for s in seeds]), np.array([g(n, s) for s in seeds]); d = go - gn
        rows.append({"metric": metric, "strategy": st, "n_seeds": len(seeds), "gain_old_labels": go.mean(), "gain_relabeled": gn.mean(), "old_minus_new": d.mean(), "p_old_minus_new": stats.ttest_1samp(d, 0).pvalue,
                     "random_old_labels": np.mean([(o[(s, "random")] + o[(s, "random_r1")]) / 2 for s in seeds]), "random_relabeled": np.mean([(n[(s, "random")] + n[(s, "random_r1")]) / 2 for s in seeds])})
df = pd.DataFrame(rows)
for m in M:
    mask = df.metric == m; p = df.loc[mask, "p_old_minus_new"].to_numpy(); order = np.argsort(p); adj = np.empty(len(p)); run = 0
    for r, i in enumerate(order): run = max(run, (len(p) - r) * p[i]); adj[i] = min(1, run)
    df.loc[mask, "p_holm"] = adj
df.to_csv(R / "oldlabels_vs_relabeled_gain_comparison.csv", index=False); print(df.round(4).to_string())

#!/usr/bin/env python3
"""Exploratory pooling of the discovery (seeds 202,303,400-413) and confirmation (414-429) halves of the old-significant-rules check:
per-seed gain over Random (mean of replicates 0,1) in area under the budget curve, 32 seeds, paired t-test, Holm over the three rules that were carried to confirmation."""
import json, glob, numpy as np, pandas as pd
from pathlib import Path
from scipy import stats
R = Path(__file__).resolve().parent / "results"; RULES = ("cluster_quota_uncertainty_lf", "dpp_pairs", "ensemble_bald")
def load(d, metric):
    out = {}
    for f in glob.glob(str(R / d / "B_groups" / "sequential" / "seed*_*.json")):
        j = json.load(open(f))
        if "checkpoints" in j: out[(j["seed"], j["strategy"])] = np.mean([j["checkpoints"][str(b)][metric] for b in (10, 20, 30, 40, 50, 60)])
    return out
rows = []
for metric in ("ideal_accuracy", "test_decisive_auc"):
    D = {**load("relabeled_v18_oldsig", metric), **load("relabeled_v18_oldsig_confirm", metric)}; seeds = sorted({s for s, _ in D})
    recs = []
    for r in RULES:
        g = np.array([D[(s, r)] - (D[(s, "random")] + D[(s, "random_r1")]) / 2 for s in seeds if (s, r) in D]); t = stats.ttest_1samp(g, 0)
        recs.append({"metric": metric, "rule": r, "n_seeds": len(g), "gain": g.mean(), "ci_half": stats.t.ppf(.975, len(g) - 1) * g.std(ddof=1) / np.sqrt(len(g)), "p": t.pvalue})
    p = np.array([x["p"] for x in recs]); order = np.argsort(p); adj = np.empty(len(p)); run = 0
    for k, i in enumerate(order): run = max(run, (len(p) - k) * p[i]); adj[i] = min(1, run)
    for x, a in zip(recs, adj): x["p_holm_3"] = a
    rows += recs
df = pd.DataFrame(rows); df.to_csv(R / "oldsig_pooled_32_seeds.csv", index=False); print(df.round(4).to_string())

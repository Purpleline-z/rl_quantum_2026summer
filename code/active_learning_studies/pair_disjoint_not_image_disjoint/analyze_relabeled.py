#!/usr/bin/env python3
"""Analysis of the relabeled-data main study (paired by seed; only seeds with every strategy complete are used).

Per metric (ideal_accuracy, test_decisive_auc primary; test_decisive_accuracy, test_decisive_log_loss secondary) and budget 10..60 revealed judgments:
mean +- 95% t-interval, paired difference to Random (percentage points), bootstrap 95% CI, paired t p-value, Holm over strategies x budgets,
area under the budget curve, and 'labels saved' = how many fewer judgments than Random's budget-60 (and budget-40) mean are needed to reach that mean.
"""
import json, glob, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

import os
ROOT = Path(__file__).resolve().parent / "results" / os.environ.get("ANALYSIS_RESULTS", "relabeled_v18_main") / os.environ.get("ANALYSIS_GROUPS", "B_groups"); OUT = ROOT.parent / "analysis"; OUT.mkdir(exist_ok=True, parents=True)
BUDGETS = (10, 20, 30, 40, 50, 60); METRICS = ("ideal_accuracy", "test_decisive_auc", "test_decisive_accuracy", "test_decisive_log_loss")
STRATS = tuple(os.environ["ANALYSIS_STRATS"].split(",")) if os.environ.get("ANALYSIS_STRATS") else ("uncertainty", "core_set", "cluster_margin_pairwise", "fisher_dopt"); RANDOMS_ALL = ("random", "random_r1", "random_r2", "random_r3", "random_r4")
rng = np.random.default_rng(12345)

rows = []
for f in glob.glob(str(ROOT / os.environ.get("ANALYSIS_KIND", "sequential") / "seed*_*.json")):
    d = json.load(open(f))
    if "checkpoints" not in d: continue
    for b, m in d["checkpoints"].items():
        for k in METRICS: rows.append({"seed": d["seed"], "strategy": d["strategy"], "budget": int(b), "metric": k, "value": m[k]})
for f in glob.glob(str(ROOT / "single" / "seed*_initial_only.json")):
    d = json.load(open(f))
    for k in METRICS: rows.append({"seed": d["seed"], "strategy": "initial_only", "budget": 0, "metric": k, "value": d[k]})
df = pd.DataFrame(rows)
need = set(STRATS) | {"random", "random_r1"}; have = df[df.budget == 60].groupby("seed").strategy.apply(set)
seeds = sorted(s for s, v in have.items() if need <= v); df = df[df.seed.isin(seeds)]
RANDOMS = tuple(r for r in RANDOMS_ALL if df[(df.strategy == r) & (df.budget == 60) & (df.metric == "ideal_accuracy")].seed.nunique() == len(seeds))  # replicates present for every complete seed
out = [f"# Relabeled-data main study: analysis\n\nComplete seeds: {len(seeds)} ({seeds[0] if seeds else '-'}..{seeds[-1] if seeds else '-'}).  Budget = acquired judgments beyond the 10 initial groups; rounds of 10.\n"]
if len(seeds) < 3: (OUT / "summary.md").write_text("\n".join(out) + "\nFewer than 3 complete seeds.\n"); sys.exit()

def wide(metric):  # seed x (strategy, budget)
    t = df[df.metric == metric].pivot_table(index="seed", columns=["strategy", "budget"], values="value"); return t
def ci(x): x = np.asarray(x, float); h = stats.t.ppf(.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x)); return x.mean(), h
def boot(diff, n=4000): idx = rng.integers(0, len(diff), (n, len(diff))); m = diff[idx].mean(1); return np.percentile(m, [2.5, 97.5])
def holm(p): 
    order = np.argsort(p); adj = np.empty(len(p)); run = 0
    for r, i in enumerate(order): run = max(run, (len(p) - r) * p[i]); adj[i] = min(1, run)
    return adj

tables = []
for metric in METRICS:
    W = wide(metric); rand = W[[(r, b) for r in RANDOMS for b in BUDGETS]]
    rmean = pd.DataFrame({b: rand[[(r, b) for r in RANDOMS]].mean(axis=1) for b in BUDGETS})  # Random = mean of 5 replicates per seed
    sign = -1 if metric == "test_decisive_log_loss" else 1  # positive = better
    recs = []
    for s in STRATS + ("random_r1",):
        for b in BUDGETS:
            diff = sign * (W[(s, b)] - (rmean[b] if s != "random_r1" else W[("random", b)])).to_numpy()
            lo, hi = boot(diff); t = stats.ttest_1samp(diff, 0.0)
            recs.append({"metric": metric, "strategy": s, "budget": b, "mean": W[(s, b)].mean(), "ci95": ci(W[(s, b)])[1], "random_mean": rmean[b].mean(),
                         "diff_vs_random": diff.mean(), "diff_lo": lo, "diff_hi": hi, "p": t.pvalue, "n_seeds": len(diff)})
    r = pd.DataFrame(recs); mask = r.strategy.isin(STRATS); r.loc[mask, "p_holm"] = holm(r.loc[mask, "p"].to_numpy()); tables.append(r)
res = pd.concat(tables); res.to_csv(OUT / "paired_vs_random.csv", index=False)

# area under budget curve and labels saved
extra = []
for metric in ("ideal_accuracy", "test_decisive_auc"):
    W = wide(metric); rmean = pd.DataFrame({b: W[[(r, b) for r in RANDOMS]].mean(axis=1) for b in BUDGETS})
    for s in STRATS:
        aubc = (W[[(s, b) for b in BUDGETS]].mean(axis=1).to_numpy() - rmean.mean(axis=1).to_numpy()); lo, hi = boot(aubc)
        saved = {}
        for target_b in (40, 60):
            def need(curve_mean, target):  # smallest (interpolated) budget at which a mean curve reaches the target; nan if never
                for i, b in enumerate(BUDGETS):
                    if curve_mean[i] >= target: 
                        if i == 0: return float(b)
                        b0, v0 = BUDGETS[i - 1], curve_mean[i - 1]; return b0 + (target - v0) / (curve_mean[i] - v0 + 1e-12) * (b - b0)
                return float("nan")
            # guard: 'labels saved' only means something if Random's own curve rises over this range (seed-bootstrap 95% lower bound of the rise > 0)
            rise = (rmean[target_b] - rmean[10]).to_numpy(); rise_lo = np.percentile(rise[rng.integers(0, len(rise), (2000, len(rise)))].mean(1), 2.5)
            if rise_lo <= 0:
                saved[target_b] = (float("nan"), float("nan"), float("nan"), 1.0); continue
            vals = []
            for _ in range(2000):
                ix = rng.integers(0, len(W), len(W)); cs = np.array([W[(s, b)].to_numpy()[ix].mean() for b in BUDGETS]); cr = np.array([rmean[b].to_numpy()[ix].mean() for b in BUDGETS])
                n = need(cs, cr[BUDGETS.index(target_b)]); vals.append((target_b - n) / target_b if n == n else np.nan)
            cs0 = np.array([W[(s, b)].mean() for b in BUDGETS]); cr0 = np.array([rmean[b].mean() for b in BUDGETS]); n0 = need(cs0, cr0[BUDGETS.index(target_b)])
            saved[target_b] = ((target_b - n0) / target_b if n0 == n0 else float("nan"), *np.nanpercentile(vals, [2.5, 97.5]), float(np.mean(np.isnan(vals))))
        extra.append({"metric": metric, "strategy": s, "aubc_diff_vs_random": aubc.mean(), "aubc_lo": lo, "aubc_hi": hi, "aubc_p": stats.ttest_1samp(aubc, 0.0).pvalue,
                      **{f"saved_vs_random_at_{k}": v[0] for k, v in saved.items()}, **{f"saved_{k}_lo": v[1] for k, v in saved.items()}, **{f"saved_{k}_hi": v[2] for k, v in saved.items()},
                      **{f"saved_{k}_share_unreachable": v[3] for k, v in saved.items()}})
ex = pd.DataFrame(extra)
for m in ex.metric.unique(): ex.loc[ex.metric == m, "aubc_p_holm"] = holm(ex.loc[ex.metric == m, "aubc_p"].to_numpy())
extra = ex.to_dict("records"); ex.to_csv(OUT / "aubc_and_labels_saved.csv", index=False)

# summary
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 30)
for metric in ("ideal_accuracy", "test_decisive_auc"):
    r = res[(res.metric == metric)]; out.append(f"\n## {metric}: mean (95% CI half-width) by budget\n")
    for s in ("random",) + STRATS:
        W = wide(metric); cols = [(s, b) for b in BUDGETS] if s != "random" else [(x, b) for b in BUDGETS for x in [None]]
    tab = df[(df.metric == metric) & (df.budget.isin((0,) + BUDGETS))].copy(); tab["family"] = tab.strategy.where(~tab.strategy.str.startswith("random"), "random")
    g = tab.groupby(["family", "budget", "seed"]).value.mean().reset_index().groupby(["family", "budget"]).value.apply(lambda x: f"{x.mean():.3f}±{ci(x)[1]:.3f}").unstack()
    out.append(g.to_string())
    out.append(f"\nPaired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p\n")
    d = r[r.strategy.isin(STRATS)].copy(); d["text"] = d.apply(lambda x: f"{100*x.diff_vs_random:+.1f} [{100*x.diff_lo:+.1f},{100*x.diff_hi:+.1f}] p={x.p_holm:.2f}", axis=1)
    out.append(d.pivot(index="strategy", columns="budget", values="text").to_string())
sec = res[(res.metric == "test_decisive_log_loss") & res.strategy.isin(STRATS)]
out.append("\n## Labels saved vs Random (share of judgments; Random's mean at 40 / 60 is the target)\n"); out.append(pd.DataFrame(extra).round(3).to_string())
chk = res[(res.strategy == "random_r1") & res.metric.isin(("ideal_accuracy", "test_decisive_auc"))]
out.append("\n## Sanity: Random replicate 1 minus Random replicate 0 (should be ~0; p uncorrected)\n"); out.append(chk[["metric", "budget", "diff_vs_random", "p"]].round(4).to_string(index=False))
cond = []
for f in glob.glob(str(ROOT / "conditions" / "seed*_*.json")):
    d = json.load(open(f))
    if d["seed"] in seeds: cond.append({"seed": d["seed"], "condition": d["condition"], **{k: d[k] for k in METRICS}})
if cond:
    c = pd.DataFrame(cond); out.append("\n## Reference conditions (mean ± 95% CI over seeds)\n")
    out.append(c.groupby("condition")[list(METRICS)].agg(lambda x: f"{x.mean():.3f}±{ci(x)[1]:.3f}").to_string())
(OUT / "summary.md").write_text("\n".join(out) + "\n")

fig, ax = plt.subplots(1, 2, figsize=(11, 4))
for a, metric, name in zip(ax, ("ideal_accuracy", "test_decisive_auc"), ("Ideal-image type accuracy", "Held-out preference AUC")):
    W = wide(metric)
    for s in ("random",) + STRATS:
        cols = [(s, b) for b in BUDGETS] if s != "random" else None
        if s == "random": M = np.stack([W[[("random" if r == "random" else r, b) for r in RANDOMS]].mean(axis=1).to_numpy() for b in BUDGETS], 1) if False else np.stack([W[[(r, b) for r in RANDOMS]].mean(axis=1).to_numpy() for b in BUDGETS], 1)
        else: M = W[cols].to_numpy()
        m = M.mean(0); h = stats.t.ppf(.975, len(M) - 1) * M.std(0, ddof=1) / np.sqrt(len(M)); a.plot(BUDGETS, m, marker="o", label=s, color="k" if s == "random" else None); a.fill_between(BUDGETS, m - h, m + h, alpha=.12)
    a.set_xlabel("acquired judgments"); a.set_ylabel(name); a.legend(fontsize=7)
plt.tight_layout(); plt.savefig(OUT / "curves.pdf"); plt.savefig(OUT / "curves.png", dpi=150)
print("\n".join(out)[:6000])

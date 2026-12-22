#!/usr/bin/env python3
"""Paired (by seed) differences with bootstrap 95% CI and sign-flip permutation p (Holm within family).  Usage: paired_analysis.py RESULT_DIR MODE OUT_MD"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from summarize import load

rng = np.random.RandomState(0)
BASE = Path(__file__).resolve().parents[1] / "active_learning_studies" / "classification_baselines" / "results"

def paired(d):
    d = np.asarray(d, float); n = len(d); boot = np.array([d[rng.randint(0, n, n)].mean() for _ in range(10000)])
    flips = np.array([(d * rng.choice([-1, 1], n)).mean() for _ in range(20000)]); p = (np.sum(np.abs(flips) >= abs(d.mean()) - 1e-12) + 1) / (len(flips) + 1)
    return d.mean(), np.percentile(boot, 2.5), np.percentile(boot, 97.5), p, int((d > 0).sum()), int((d < 0).sum())

def holm(ps):
    order = np.argsort(ps); out = np.empty(len(ps)); run = 0
    for rank, i in enumerate(order): run = max(run, (len(ps) - rank) * ps[i]); out[i] = min(1, run)
    return out

def main(res_dir, mode, out_md):
    runs = load(res_dir, mode); seeds = sorted({s for s, _ in runs}); conds = sorted({c for _, c in runs})
    lines = [f"# Justin Classifier2 recipe, {mode}: {len(seeds)} seeds ({seeds[0]}..{seeds[-1]}), conditions {conds}", ""]
    lines += ["| condition | ideal accuracy mean (sd) | preference AUC mean (sd) | preference accuracy |", "|---|---|---|---|"]
    for c in conds:
        a = np.array([runs[(s, c)]["ideal_accuracy"] for s in seeds]); u = np.array([runs[(s, c)]["pref_auc"] for s in seeds]); pa = np.array([runs[(s, c)]["pref_accuracy"] for s in seeds])
        lines.append(f"| {c} | {a.mean():.3f} ({a.std(ddof=1):.3f}) | {u.mean():.3f} ({u.std(ddof=1):.3f}) | {pa.mean():.3f} |")
    for endpoint, key in (("ideal-image accuracy", "ideal_accuracy"), ("preference AUC", "pref_auc")):
        rows = []
        for x, y in (("A", "B"), ("A", "C"), ("B", "C")):
            if x in conds and y in conds: rows.append((f"{x} - {y}", paired([runs[(s, x)][key] - runs[(s, y)][key] for s in seeds])))
        hp = holm([r[1][3] for r in rows])
        lines += ["", f"## Paired differences, {endpoint} (points = x100)", "", "| contrast | mean diff | 95% CI | seeds + / - | p (perm) | Holm p |", "|---|---|---|---|---|---|"]
        lines += [f"| {n} | {m*100:+.1f} | [{lo*100:+.1f}, {hi*100:+.1f}] | {pos}/{neg} | {p:.4f} | {h:.4f} |" for (n, (m, lo, hi, p, pos, neg)), h in zip(rows, hp)]
    # baselines on the same splits (88 reference / 56 test ideal images, same seeds)
    fro = pd.read_csv(BASE / "relabeled_v18_frozen" / "metrics.csv"); fin = pd.read_csv(BASE / "relabeled_v18_finetune_all" / "metrics.csv")
    base = {"SimCLR + logistic regression": fro[(fro.extractor == "simclr_resnet18") & (fro["head"] == "logreg")], "ImageNet ResNet-18 + logistic regression": fro[(fro.extractor == "imagenet_resnet18") & (fro["head"] == "logreg")],
            "fine-tuned SimCLR ResNet-18 (CE)": fin[fin.extractor == "finetune_simclr_resnet18"], "fine-tuned ImageNet ResNet-18 (CE)": fin[fin.extractor == "finetune_imagenet_resnet18"]}
    lines += ["", "## Ideal-image accuracy vs existing classifiers on the same seeds/splits (paired by seed; points = x100)", "",
              "| Justin cond | baseline | baseline mean | cond mean | diff | 95% CI | p | Holm p |", "|---|---|---|---|---|---|---|---|"]
    for c in conds:
        rows = []
        for name, df in base.items():
            b = df.set_index("seed").accuracy; assert set(seeds) <= set(b.index)
            rows.append((name, b.loc[seeds].mean(), paired([runs[(s, c)]["ideal_accuracy"] - b.loc[s] for s in seeds])))
        hp = holm([r[2][3] for r in rows])
        lines += [f"| {c} | {n} | {bm:.3f} | {np.mean([runs[(s, c)]['ideal_accuracy'] for s in seeds]):.3f} | {m*100:+.1f} | [{lo*100:+.1f}, {hi*100:+.1f}] | {p:.4f} | {h:.4f} |" for (n, bm, (m, lo, hi, p, pos, neg)), h in zip(rows, hp)]
    pc = {c: np.mean([np.array(runs[(s, c)]["confusion"]) for s in seeds], axis=0) for c in conds}
    lines += ["", "## Mean per-class accuracy and confusion (rows = truth, cols = predicted; classes " + ", ".join(runs[(seeds[0], conds[0])]["classes"]) + ")", ""]
    for c in conds:
        pcls = {k: np.mean([runs[(s, c)]["per_class"][k]["accuracy"] for s in seeds]) for k in runs[(seeds[0], c)]["per_class"]}
        lines += [f"- {c}: per-class accuracy " + ", ".join(f"{k} {v:.2f}" for k, v in pcls.items()), f"  mean confusion counts: {np.round(pc[c], 2).tolist()}"]
    Path(out_md).write_text("\n".join(lines) + "\n"); print("\n".join(lines))

if __name__ == "__main__": main(*sys.argv[1:4])

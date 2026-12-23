#!/usr/bin/env python3
"""Side-by-side of Justin-original 30-epoch, 100-epoch variant and convergence-adjusted 300-epoch frozen classifiers (32 discovery seeds), plus paired 300-vs-30 differences."""
import sys; from pathlib import Path
import numpy as np
from summarize import load
from paired_analysis import paired
R = Path(__file__).parent / "results"
runs = {"30 (Justin original)": load(R / "discovery_bank", "bank"), "100": load(R / "discovery_bank_100ep", "bank"), "300 (adjusted)": load(R / "discovery_bank_300ep", "bank")}
seeds = sorted({s for s, _ in runs["300 (adjusted)"]})
L = ["# Frozen Justin Classifier2: 30 vs 100 vs 300 epochs, 32 discovery seeds", "", "| cond | epochs | ideal acc | pref AUC | pref acc |", "|---|---|---|---|---|"]
for c in "ABC":
    for k, r in runs.items():
        L.append(f"| {c} | {k} | {np.mean([r[(s,c)]['ideal_accuracy'] for s in seeds]):.3f} | {np.mean([r[(s,c)]['pref_auc'] for s in seeds]):.3f} | {np.mean([r[(s,c)]['pref_accuracy'] for s in seeds]):.3f} |")
L += ["", "## Paired 300 - 30 (points x100, bootstrap 95% CI)", "", "| cond | endpoint | diff | CI | seeds +/- |", "|---|---|---|---|---|"]
for c in "ABC":
    for key, nm in (("ideal_accuracy", "ideal acc"), ("pref_auc", "pref AUC")):
        m, lo, hi, p, pos, neg = paired([runs["300 (adjusted)"][(s, c)][key] - runs["30 (Justin original)"][(s, c)][key] for s in seeds])
        L.append(f"| {c} | {nm} | {m*100:+.1f} | [{lo*100:+.1f}, {hi*100:+.1f}] | {pos}/{neg} |")
L += ["", "## Final-epoch training loss (mean epoch loss, last 5 epochs; Justin's own logged loss)", "", "| cond | 30 | 100 | 300 |", "|---|---|---|---|"]
for c in "ABC":
    L.append(f"| {c} | " + " | ".join(f"{np.mean([np.mean([e['loss'] for e in r[(s,c)]['training']['epochs'][-5:]]) for s in seeds]):.3f}" for r in runs.values()) + " |")
t = "\n".join(L) + "\n"; (R / "classifier_recipe_comparison.md").write_text(t); print(t)

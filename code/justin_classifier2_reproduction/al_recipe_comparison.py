#!/usr/bin/env python3
"""Side-by-side: Justin-original 30-epoch frozen AL vs convergence-adjusted 300-epoch frozen AL (32 discovery seeds).  Reads the analyze_relabeled.py outputs only."""
from pathlib import Path
import pandas as pd
R = Path(__file__).resolve().parents[1] / "active_learning_studies" / "pair_disjoint_not_image_disjoint" / "results"
RUNS = {"30 ep (Justin original)": "relabeled_v18_justin_frozen_al", "300 ep (adjusted)": "relabeled_v18_justin_frozen_al_300ep"}
NAME = {"uncertainty": "Uncertainty", "core_set": "Core-set", "cluster_margin_pairwise": "Cluster-Margin", "fisher_dopt": "Fisher D-opt"}
L = ["# Active learning: Justin-original (30 ep) vs convergence-adjusted (300 ep), frozen encoder, 32 discovery seeds", "",
     "Difference to Random = mean of the 5 Random replicates, paired by seed, points x100. 'AUBC' = difference of the ARITHMETIC MEAN of the six checkpoint values (10..60), not a trapezoid area. Holm over the 4 strategies.", ""]
for kind in ("sequential", "single"):
    for metric, mname in (("ideal_accuracy", "ideal-image accuracy"), ("test_decisive_auc", "preference AUC (decisive test pairs)")):
        L += [f"## {kind}, {mname}", "", "| strategy | 30 ep: budget-avg diff [95% CI] (Holm p) | 300 ep: budget-avg diff [95% CI] (Holm p) |", "|---|---|---|"]
        T = {}
        for lab, d in RUNS.items(): T[lab] = pd.read_csv(R / d / f"analysis_{kind}" / "aubc_and_labels_saved.csv"); T[lab] = T[lab][T[lab].metric == metric].set_index("strategy")
        for s, n in NAME.items():
            cells = [f"{T[l].loc[s,'aubc_diff_vs_random']*100:+.1f} [{T[l].loc[s,'aubc_lo']*100:+.1f}, {T[l].loc[s,'aubc_hi']*100:+.1f}] ({T[l].loc[s,'aubc_p_holm']:.3f})" for l in RUNS]
            L.append(f"| {n} | " + " | ".join(cells) + " |")
        L.append("")
    L += [f"## {kind}: absolute level (mean over seeds)", "", "| run | metric | initial only | Random @10 | Random @60 |", "|---|---|---|---|---|"]
    for lab, d in RUNS.items():
        for metric in ("ideal_accuracy", "test_decisive_auc"):
            p = pd.read_csv(R / d / f"analysis_{kind}" / "paired_vs_random.csv"); p = p[(p.metric == metric) & (p.strategy == "fisher_dopt")].set_index("budget")
            import json, glob, numpy as np
            ini = np.mean([json.load(open(f))[{"ideal_accuracy": "ideal_accuracy", "test_decisive_auc": "test_decisive_auc"}[metric]] for f in glob.glob(str(R / d / "B_groups" / "single" / "seed*_initial_only.json"))])
            L.append(f"| {lab} | {metric} | {ini:.3f} | {p.loc[10,'random_mean']:.3f} | {p.loc[60,'random_mean']:.3f} |")
    L.append("")
t = "\n".join(L) + "\n"; (Path(__file__).parent / "results" / "al_recipe_comparison.md").write_text(t); print(t)

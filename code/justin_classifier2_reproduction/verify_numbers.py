#!/usr/bin/env python3
"""Independent recomputation (from raw cell/run JSONs only) of the headline numbers quoted in the project report."""
import json, glob, numpy as np
from pathlib import Path
R = Path(__file__).resolve().parent / "results"; AL = Path(__file__).resolve().parents[1] / "active_learning_studies/pair_disjoint_not_image_disjoint/results"
out = []
for lab, d in (("30", "discovery_bank"), ("100", "discovery_bank_100ep"), ("300", "discovery_bank_300ep"), ("B147 (30ep,147 samples)", "discovery_bank_Bmatched")):
    for c in "ABC":
        fs = sorted((R / d).glob(f"bank_seed*_{c}.json"))
        if not fs: continue
        r = [json.load(open(f)) for f in fs]
        out.append(f"classifier {lab} epochs cond {c}: n={len(r)} acc={np.mean([x['ideal_accuracy'] for x in r]):.4f} auc={np.mean([x['pref_auc'] for x in r]):.4f}")
for lab, d in (("30", "relabeled_v18_justin_frozen_al"), ("300", "relabeled_v18_justin_frozen_al_300ep")):
    for kind in ("sequential", "single"):
        cells = {}
        for f in glob.glob(str(AL / d / "B_groups" / kind / "seed*_*.json")):
            c = json.load(open(f)); cells[(c["seed"], c["strategy"])] = c
        seeds = sorted({s for s, _ in cells}); rnd = ["random", "random_r1", "random_r2", "random_r3", "random_r4"]
        val = lambda c, key: np.mean([c["checkpoints"][b][key] for b in ("10", "20", "30", "40", "50", "60")])
        for key in ("ideal_accuracy", "test_decisive_auc"):
            for st in ("uncertainty", "core_set", "cluster_margin_pairwise", "fisher_dopt"):
                dif = [val(cells[(s, st)], key) - np.mean([val(cells[(s, r)], key) for r in rnd]) for s in seeds]
                out.append(f"AL {lab}ep {kind} {key} {st}: seeds={len(seeds)} budget-avg diff vs Random = {np.mean(dif)*100:+.2f}")
print("\n".join(out)); (R / "verify_numbers.txt").write_text("\n".join(out) + "\n")

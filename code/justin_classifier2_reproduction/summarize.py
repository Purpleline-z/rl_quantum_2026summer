#!/usr/bin/env python3
"""Summaries of run_reproduction.py outputs: convergence table (per-epoch loss by source) and per-condition accuracy/AUC with paired differences."""
import json, sys
from pathlib import Path
import numpy as np

def load(d, mode):
    return {(r["seed"], r["condition"]): r for r in (json.load(open(f)) for f in sorted(Path(d).glob(f"{mode}_seed*_*.json")))}

def convergence(runs):
    for (s, c), r in sorted(runs.items()):
        ep = r["training"]["epochs"]; pick = [0, 4, 9, 14, 19, 24, 29]
        print(f"seed {s} cond {c}  updates={r['training']['optimizer_updates']}  proportions={ {k: round(v,3) for k,v in r['training']['source_proportions'].items()} }  train {r['training']['train_seconds']:.0f}s")
        print("   epoch  loss   pairwise  ideal   bad    lr")
        for i in pick:
            e = ep[i]; f = lambda x: "  -  " if x is None else f"{x:.3f}"
            print(f"   {e['epoch']:>4}  {e['loss']:.3f}  {f(e['loss_pairwise'])}     {f(e['loss_ideal'])}  {f(e['loss_bad'])}  {e['lr_after_step']:.6f}")

def table(runs):
    conds = sorted({c for _, c in runs}); seeds = sorted({s for s, _ in runs})
    print("cond  n   ideal_acc   pref_AUC   pref_acc   justin_holdout_acc")
    for c in conds:
        rs = [runs[(s, c)] for s in seeds if (s, c) in runs]
        m = lambda k: f"{np.mean([r[k] for r in rs]):.3f}"
        print(f"{c:>4} {len(rs):>3}   {m('ideal_accuracy')}      {m('pref_auc')}     {m('pref_accuracy')}     {m('justin_holdout_accuracy')}")
    print("per seed ideal accuracy:"); [print("  seed", s, {c: round(runs[(s, c)]["ideal_accuracy"], 3) for c in conds if (s, c) in runs}) for s in seeds]
    print("per seed pref AUC:"); [print("  seed", s, {c: round(runs[(s, c)]["pref_auc"], 3) for c in conds if (s, c) in runs}) for s in seeds]

if __name__ == "__main__":
    runs = load(sys.argv[1], sys.argv[2]); convergence(runs) if "--conv" in sys.argv else None; table(runs)

#!/usr/bin/env python3
"""Summarise results/bank_validation_dev: K=32 bank vs exact live augmentation, dev seeds, Justin 30-epoch recipe, frozen encoder.  Descriptive only (3 seeds)."""
import json, sys
from pathlib import Path
import numpy as np
d = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "results" / "bank_validation_dev"); out = Path(sys.argv[2]) if len(sys.argv) > 2 else None
R = {}
for f in sorted(d.glob("*.json")):
    r = json.load(open(f)); R[(r["seed"], r["method"], r["head_seed"])] = r
seeds = sorted({k[0] for k in R})
def m(r):
    ep = r["training"]["epochs"]; dg = r["training"]["diagnostic"]["per_epoch"][-1]
    return dict(acc=r["ideal_accuracy"], auc=r["pref_auc"], pacc=r["pref_accuracy"], loss_last5=np.mean([e["loss"] for e in ep[-5:]]), loss_all=np.mean([e["loss"] for e in ep]),
                d_pair=dg["pairwise"], d_ideal=dg["ideal"], d_bad=dg["bad"], d_w=.6 * dg["pairwise"] + .25 * dg["ideal"] + .15 * dg["bad"], enc=r["training"]["encoder_max_abs_change_vs_checkpoint"])
L = ["# Augmentation-bank (K=32) validation vs exact per-draw live augmentation", "",
     "Frozen encoder (BatchNorm eval), condition-A rows, Justin's original 30-epoch recipe, dev seeds only. Each method trained with two training seeds (s, s+1000). "
     "`diag` = loss on a fixed set of 200 training-only samples (same sampler RNG for both methods; images are cached views for bank, freshly augmented pixels for live). `enc change` = max |param/buffer - checkpoint| over the whole encoder incl. BatchNorm running stats.", "",
     "| seed | method | head seed | ideal acc | pref AUC | pref acc | mean loss last 5 ep | diag loss (0.6/0.25/0.15 weighted) | diag pair/ideal/bad | enc change |", "|---|---|---|---|---|---|---|---|---|---|"]
for k in sorted(R):
    x = m(R[k]); L.append(f"| {k[0]} | {k[1]} | {k[2]} | {x['acc']:.3f} | {x['auc']:.3f} | {x['pacc']:.3f} | {x['loss_last5']:.3f} | {x['d_w']:.3f} | {x['d_pair']:.3f}/{x['d_ideal']:.3f}/{x['d_bad']:.3f} | {x['enc']} |")
L += ["", "## Differences (bank - live) vs training-seed difference within one method (same data, same recipe; |head s - head s+1000|)", "",
      "| seed | metric | bank-live (mean over the 2 training seeds) | bank-live (head s) | bank-live (head s+1000) | bank: head s vs s+1000 | live: head s vs s+1000 |", "|---|---|---|---|---|---|---|"]
allb = {k: [] for k in ("acc", "auc", "loss_last5", "d_w")}; alls = {k: [] for k in allb}
for s in seeds:
    for key, name in (("acc", "ideal acc"), ("auc", "pref AUC"), ("loss_last5", "train loss last 5 ep"), ("d_w", "diag loss")):
        v = {(me, h): m(R[(s, me, h)])[key] for me in ("bank", "live") for h in (s, s + 1000) if (s, me, h) in R}
        if len(v) < 4: continue
        d1, d2 = v["bank", s] - v["live", s], v["bank", s + 1000] - v["live", s + 1000]; wb, wl = v["bank", s] - v["bank", s + 1000], v["live", s] - v["live", s + 1000]
        L.append(f"| {s} | {name} | {(d1+d2)/2:+.4f} | {d1:+.4f} | {d2:+.4f} | {wb:+.4f} | {wl:+.4f} |"); allb[key].append((d1 + d2) / 2); alls[key] += [abs(wb), abs(wl)]
L += ["", "## Across seeds", "", "| metric | mean(bank-live) | min..max of the per-seed bank-live | mean absolute within-method training-seed difference |", "|---|---|---|---|"]
for k in allb:
    if allb[k]: L.append(f"| {k} | {np.mean(allb[k]):+.4f} | {min(allb[k]):+.4f}..{max(allb[k]):+.4f} | {np.mean(alls[k]):.4f} |")
# prediction agreement on the 56 test images
L += ["", "## Per-image prediction agreement (56 test images)", "", "| seed | bank vs live, same training seed | bank vs bank (two seeds) | live vs live (two seeds) |", "|---|---|---|---|"]
P = lambda r: [p["pred"] for p in r["predictions"]]
ag = lambda a, b: np.mean([x == y for x, y in zip(P(a), P(b))])
for s in seeds:
    try: L.append(f"| {s} | {ag(R[s,'bank',s],R[s,'live',s]):.3f} / {ag(R[s,'bank',s+1000],R[s,'live',s+1000]):.3f} | {ag(R[s,'bank',s],R[s,'bank',s+1000]):.3f} | {ag(R[s,'live',s],R[s,'live',s+1000]):.3f} |")
    except KeyError: pass
text = "\n".join(L) + "\n"; print(text)
if out: out.write_text(text)

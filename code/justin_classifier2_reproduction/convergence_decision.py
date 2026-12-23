#!/usr/bin/env python3
"""Apply the pre-registered rule of CONVERGENCE_CRITERION.md to results/convergence_dev (training-only quantities)."""
import json, sys
from pathlib import Path
import numpy as np
D = Path(sys.argv[1]); LADDER = [30, 100, 200, 300, 400]; P = {"pairwise": .60, "ideal": .25, "bad": .15}
runs = {}
for f in D.glob("seed*_level*_E*.json"):
    r = json.load(open(f)); runs[(r["seed"], r["level"], r["epochs"])] = r
have = sorted({e for _, _, e in runs}); seeds = sorted({s for s, _, _ in runs}); levels = ["0", "10", "30", "60", "full_pool"]
def final(r): return r["diagnostic"]["per_epoch"][-1]
def total(r): e = final(r); return sum(P[s] * e[s] for s in P)
lines = [f"# Convergence decision (training-only; fixed diagnostic samples n=1500; seeds {seeds}; epochs run: {have})", "",
         "Final fixed-sample loss L (proportion-weighted 0.60 pairwise / 0.25 ideal / 0.15 bad), mean over 3 dev seeds:", "", "| label set | " + " | ".join(f"E={e}" for e in have) + " |", "|---|" + "---|" * len(have)]
for lv in levels: lines.append(f"| {lv} | " + " | ".join(f"{np.mean([total(runs[(s, lv, e)]) for s in seeds]):.4f}" for e in have) + " |")
lines += ["", "Per-source final fixed-sample loss (mean over all 15 runs):", "", "| source | " + " | ".join(f"E={e}" for e in have) + " |", "|---|" + "---|" * len(have)]
for src in P: lines.append(f"| {src} | " + " | ".join(f"{np.mean([final(runs[(s, lv, e)])[src] for s in seeds for lv in levels]):.4f}" for e in have) + " |")
decision = None; lines += ["", "## Rule: E converged if C1 (mean relative improvement to next E' < 2%) and C2 (each label-set level < 4%)", "", "| E -> E' | C1 mean improvement | C2 worst level (mean over seeds) | pass | D1 last-10%-epochs change in L (mean) | D2 source changes (pairwise / ideal / bad, %) |", "|---|---|---|---|---|---|"]
for a, b in zip(LADDER, LADDER[1:]):
    if a not in have or b not in have: continue
    imp = {lv: np.mean([(total(runs[(s, lv, a)]) - total(runs[(s, lv, b)])) / total(runs[(s, lv, a)]) for s in seeds]) for lv in levels}
    c1 = np.mean([(total(runs[(s, lv, a)]) - total(runs[(s, lv, b)])) / total(runs[(s, lv, a)]) for s in seeds for lv in levels]); worst = max(imp.values()); ok = c1 < .02 and worst < .04
    d1 = np.mean([(lambda pe, E: (sum(P[x] * pe[int(round(.9 * E))][x] for x in P) - sum(P[x] * pe[-1][x] for x in P)) / sum(P[x] * pe[int(round(.9 * E))][x] for x in P))(runs[(s, lv, a)]["diagnostic"]["per_epoch"], a) for s in seeds for lv in levels])
    d2 = [100 * np.mean([(final(runs[(s, lv, b)])[x] - final(runs[(s, lv, a)])[x]) / final(runs[(s, lv, a)])[x] for s in seeds for lv in levels]) for x in P]
    lines.append(f"| {a} -> {b} | {100*c1:.2f}% | {100*worst:.2f}% ({max(imp, key=imp.get)}) | {'PASS' if ok else 'fail'} | {100*d1:.2f}% | " + " / ".join(f"{x:+.1f}" for x in d2) + " |")
    if ok and decision is None: decision = a
lines += ["", "## Gradient / optimisation diagnostics (mean over 15 runs)", "", "| E | mean grad-norm first 10% updates | last 10% | fraction clipped (>1.0) | mean noisy epoch loss last 5 epochs |", "|---|---|---|---|---|"]
for e in have:
    g1 = np.mean([np.mean(runs[(s, lv, e)]["diagnostic"]["grad_norm"][: max(1, len(runs[(s, lv, e)]["diagnostic"]["grad_norm"]) // 10)]) for s in seeds for lv in levels])
    g2 = np.mean([np.mean(runs[(s, lv, e)]["diagnostic"]["grad_norm"][-max(1, len(runs[(s, lv, e)]["diagnostic"]["grad_norm"]) // 10):]) for s in seeds for lv in levels])
    fc = np.mean([np.mean(np.array(runs[(s, lv, e)]["diagnostic"]["grad_norm"]) > 1.0) for s in seeds for lv in levels]); ne = np.mean([np.mean(runs[(s, lv, e)]["epoch_loss_noisy"][-5:]) for s in seeds for lv in levels])
    lines.append(f"| {e} | {g1:.3f} | {g2:.3f} | {fc:.3f} | {ne:.4f} |")
lines += ["", f"**Decision by the pre-registered rule: " + (f"E = {decision} epochs (smallest converged E)" if decision else f"no E in {have} converged against its successor yet -> run the next ladder value (cap 300)") + "**"]
Path(sys.argv[2]).write_text("\n".join(lines) + "\n"); print("\n".join(lines))

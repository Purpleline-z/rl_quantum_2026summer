# Convergence decision (training-only; fixed diagnostic samples n=1500; seeds [42, 79, 123]; epochs run: [30, 100, 200, 300, 400])

Final fixed-sample loss L (proportion-weighted 0.60 pairwise / 0.25 ideal / 0.15 bad), mean over 3 dev seeds:

| label set | E=30 | E=100 | E=200 | E=300 | E=400 |
|---|---|---|---|---|---|
| 0 | 0.3116 | 0.2601 | 0.2330 | 0.2173 | 0.2072 |
| 10 | 0.3107 | 0.2630 | 0.2404 | 0.2260 | 0.2160 |
| 30 | 0.3416 | 0.2962 | 0.2727 | 0.2605 | 0.2535 |
| 60 | 0.3299 | 0.2808 | 0.2606 | 0.2509 | 0.2439 |
| full_pool | 0.3409 | 0.3012 | 0.2823 | 0.2726 | 0.2663 |

Per-source final fixed-sample loss (mean over all 15 runs):

| source | E=30 | E=100 | E=200 | E=300 | E=400 |
|---|---|---|---|---|---|
| pairwise | 0.2698 | 0.2313 | 0.2059 | 0.1923 | 0.1822 |
| ideal | 0.3921 | 0.3009 | 0.2625 | 0.2429 | 0.2334 |
| bad | 0.4471 | 0.4416 | 0.4574 | 0.4626 | 0.4645 |

## Rule: E converged if C1 (mean relative improvement to next E' < 2%) and C2 (each label-set level < 4%)

| E -> E' | C1 mean improvement | C2 worst level (mean over seeds) | pass | D1 last-10%-epochs change in L (mean) | D2 source changes (pairwise / ideal / bad, %) |
|---|---|---|---|---|---|
| 30 -> 100 | 14.29% | 16.44% (0) | fail | 0.07% | -14.3 / -23.5 / -1.3 |
| 100 -> 200 | 8.10% | 10.40% (0) | fail | 0.05% | -11.2 / -13.2 / +3.6 |
| 200 -> 300 | 4.87% | 6.73% (0) | fail | 0.02% | -7.1 / -7.7 / +1.2 |
| 300 -> 400 | 3.40% | 4.68% (0) | fail | 0.07% | -5.7 / -4.1 / +0.5 |

## Gradient / optimisation diagnostics (mean over 15 runs)

| E | mean grad-norm first 10% updates | last 10% | fraction clipped (>1.0) | mean noisy epoch loss last 5 epochs |
|---|---|---|---|---|
| 30 | 5.251 | 3.016 | 1.000 | 0.3325 |
| 100 | 4.240 | 2.822 | 0.998 | 0.2825 |
| 200 | 3.686 | 3.053 | 0.995 | 0.2690 |
| 300 | 3.432 | 3.086 | 0.994 | 0.2403 |
| 400 | 3.268 | 3.168 | 0.992 | 0.2447 |

**Decision by the pre-registered rule: no E in [30, 100, 200, 300, 400] converged against its successor yet -> run the next ladder value (cap 300)**

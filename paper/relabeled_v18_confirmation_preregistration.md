# Confirmation run on fresh seeds (written before any of these seeds was run)

Discovery set: seeds 202, 303, 400-429 (32 seeds), `code/active_learning_studies/pair_disjoint_not_image_disjoint/results/relabeled_v18_main`.
Confirmation set: seeds 430-461 (32 new seeds), same protocol and frozen recipe (lr 3e-3, 3000 full-batch steps, split B, 88 reference / 56 ideal-test images, no validation set, rounds of 10 judgments, budgets 10..60, Random replicates 0 and 1, strategies Uncertainty, Core-set, Cluster-Margin, Fisher D-optimal). Nothing in the code or recipe changes.

What the discovery set showed (so the hypotheses below are not a surprise): ideal-image accuracy does not depend on pair labels or on the strategy (anchors only 0.891, all strategies 0.86-0.87); held-out preference AUC rises with labels (initial 0.893, Random at 60 judgments 0.906, all pool 0.918, shuffled labels 0.596) and all four strategies lie 0.4-1.7 points above Random at most budgets, with no per-budget difference significant after Holm correction (smallest p = 0.09).

Confirmatory hypotheses (one-sided in direction, tested two-sided): for each strategy S in {Uncertainty, Core-set, Cluster-Margin, Fisher D-optimal}, the paired difference of the area under the budget curve (mean over budgets 10-60) of held-out preference AUC, S minus mean of the Random replicates, is non-zero. Paired t-test over the 32 new seeds, Holm correction over the four strategies. The discovery set suggests Fisher D-optimal is positive; this is the lead hypothesis, but all four are corrected together.
Secondary (reported, not confirmatory): per-budget differences with Holm over strategies x budgets; ideal-image accuracy; accuracy and log-loss of held-out preferences.
Reporting rule: discovery and confirmation sets are reported separately; a pooled 64-seed table is labelled exploratory. If a hypothesis is not confirmed, it is reported as not confirmed.

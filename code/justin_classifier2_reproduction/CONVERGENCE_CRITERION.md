# Convergence criterion for the frozen Justin classifier — fixed BEFORE any convergence run (2026-12-23)

Scope: dev seeds 42, 79, 123 only. Only TRAINING quantities are used: no held-out accuracy, AUC or any test metric is computed, printed or used in this study.
Everything of Justin's recipe stays unchanged (architecture, dropout 0.1, AdamW 1e-4/wd 1e-4, batch 16, 500 samples/epoch, clip 1.0, 60/25/15 sampling, 70/30 anchoring, bad-vs-trajectory, four outcome losses, augmentation = the K=32 bank, inference).
The ONLY thing varied is the number of epochs E in {30, 100, 200}; in Justin's train() this also sets the cosine period (T_max = E), so a longer run is a different schedule, not the same schedule continued. Further values (300, then 400) are run only if the rule below says 200 (300) is not yet converged.

Label sets (annotation budgets), per dev seed: initial judgments only (0 revealed), +10, +30, +60 randomly revealed pool judgments (fixed draw, seed-dependent only), and the full pool (condition A). Five levels x 3 seeds = 15 runs per E.

Fixed training-only diagnostic samples: for each (seed, label set) one set of N = 1500 samples drawn ONCE from Justin's own sampler (UnifiedDataset on that label set, same sources, fixed RNG 987654, fixed augmented views) and kept for all E. After every epoch the model (eval mode, dropout off) is scored on this fixed set: per-source mean loss L_pairwise, L_ideal, L_bad and the proportion-weighted total L = sum_s p_s L_s with Justin's sampling proportions (0.60/0.25/0.15; 0/0.85/0.15 when there are no pairwise judgments). Also logged: learning rate per epoch, pre-clipping gradient norm per update, the noisy training-sample epoch loss (reported but NOT used for decisions).

Criterion. Let L(E) be the fixed-sample total loss at the END of a run with E epochs. Recipe E is "converged" if, against the next longer recipe E' in the ladder 30 -> 100 -> 200 -> 300 -> 400:
  C1 (overall): mean over the 15 runs of (L(E) - L(E'))/L(E) < 2%;
  C2 (each budget): for each of the five label-set levels, the mean over seeds of the same relative improvement < 4% (so no annotation budget is left unconverged).
Reported for diagnosis, not part of the decision: (D1) whether the last 10% of epochs (cosine lr below 2.5% of its peak) still lowers L by more than 0.5%, i.e. whether the plateau of a run is just lr -> 0; (D2) per-source relative changes E -> E' (a source that gets worse by more than 5% while the total improves is flagged as a trade-off); (D3) mean pre-clip gradient norm in the first vs last 10% of updates and the fraction of clipped updates.
Selection: the smallest E in the ladder that satisfies C1 and C2 against its successor. Cost cap: E <= 300 epochs (>= 10x Justin's 30-epoch cost). If no E <= 300 satisfies the rule, the largest E within the cap is used and the lack of convergence is reported.
The chosen recipe is a separate "convergence-adjusted frozen classifier" (identical to Justin's except epochs/cosine period) and is used identically for every acquisition strategy. Justin's original 30-epoch results are kept next to it.

# Analysis plan — active learning with Justin's Classifier2 recipe (frozen encoder)
Written BEFORE any formal (32-seed) run; fixed. Upstream: ymeng3/Quantum @ bc19e167586da25ac314b5aa7c116e8d48141723.

Design (unchanged from the main study on the relabeled data, only the head training differs)
- Data: v1.8-relabeled, Split B (pair-level 20% hold-out, no validation set), Twinned excluded, Confidence ignored, 88 reference / 56 test ideal images, seeds 202, 303, 400-429 (32). Dev seeds 42/79/123 for checks only. Seeds 430-461 are reserved and NOT used.
- Unit of acquisition: one judgment (pair, reconstruction type). Initial labelled set: the judgments of the 10 initial groups. Pool: judgments of all remaining training groups. Budget checkpoints: 10, 20, 30, 40, 50, 60 revealed judgments. Modes: single-shot (each budget selected once from the initial-only model) AND sequential (rounds of 10; nested). Both are primary.
- Strategies: Random (five replicates: random, random_r1..r4), Uncertainty, Core-set, Cluster-Margin, Fisher D-optimal. The same initial set, pool, references, trajectory images and bad images for every strategy of a seed.
- Training at every fit: Justin's train() unmodified (frozen encoder, K=32 augmented-view bank), from scratch (fresh head, seed = study seed; no warm start), 30 epochs x 500 samples, 960 updates, lr 1e-4 AdamW wd 1e-4, cosine, batch 16, dropout 0.1, 60/25/15 sampling, four outcome losses; reference win-rate inference.
- Judgments whose images are byte-identical to held-out images (SHA-256) are removed from initial/pool for ALL strategies (28 of 67 seeds had one such group of 4 judgments).

Endpoints (unchanged): ideal-image accuracy (56 test images) and held-out preference AUC (decisive test rows); secondary: preference accuracy, log-loss.
Analysis (unchanged code: analyze_relabeled.py): per seed, Random reference = mean of the five Random replicates; paired difference (strategy - Random mean) per seed; bootstrap 95% CI over seeds (4000 resamples); paired t-test p; Holm over the 4 strategies.
- Primary test family per endpoint and per mode: the budget-averaged difference = mean over the six budget checkpoints (arithmetic mean of the checkpoint values; the script and old tables call it "AUBC", but it is NOT a trapezoidal integral and is not computed as one), Holm over the 4 strategies. Per-budget differences are secondary (Holm over strategies x budgets).
- No tuning on test results, no additional strategies, no change of endpoints. If the original recipe is not converged it is still the reported result; any modified recipe would be a separate, labelled condition.

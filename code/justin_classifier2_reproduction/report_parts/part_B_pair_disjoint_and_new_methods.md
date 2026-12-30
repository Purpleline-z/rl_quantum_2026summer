# Part B: Pair-disjoint active-learning studies, judgment-unit study, new-methods preregistrations, graph exploration, budget-curve / calibration studies

Scope of this part: the historical and methodological active-learning (AL) studies in `code/active_learning_studies/pair_disjoint_not_image_disjoint/` and `code/active_learning_program/`, plus top-level `NEW_METHODS_LOG.md`, `TODO_PROMPTS_FOR_REVIEW.md`, `pseudo code.md`, `logs/` and `colab/`. This is a technical digest, not paper prose. Every number is copied from the file named next to it. Where two documents disagree both are quoted and the conflict is flagged. `UNCLEAR:` marks anything that could not be resolved from the repository.

Path abbreviations used throughout (all relative to `/home/user/rl_quantum_2026summer/`):

- `PD/` = `code/active_learning_studies/pair_disjoint_not_image_disjoint/`
- `AP/` = `code/active_learning_program/`
- `ROOT/` = repository root

## 0. Read-me-first caveats (data version, seeds, headline eligibility)

1. **Dataset version.** Project standing rule: headline results use dataset `v1.8-relabeled`. Every study in this part was run on the cleaned **v1.8** CSV (the default of `RHEED_DATASET_VERSION` in the pipeline code is `"v1.8"`; `"v1.8-relabeled"` was added on 2026-12-21, commit dd91ed9ba; all documents in this slice are dated 2026-10-08/09 or earlier). The run manifests do not store the dataset version, so this is inferred from the code default and the dates. UNCLEAR: no manifest records the version explicitly. Consequence: **none of the results in this part are headline-eligible**; they are historical/methodological evidence on v1.8 with the pair-disjoint protocol.
2. **Seed ranges.** The reserved confirmation seeds of the relabeled main study are 430-461 (`paper/experiment_protocol.md`, `paper/relabeled_v18_confirmation_preregistration.md`). The older graph-exploration replication used seeds 430-459 (split B) and phase 2 used 430-449 on v1.8 with the judgment-unit design. UNCLEAR: whether the reservation applies to this older, different-data, different-protocol work; the numbers coincide, the studies do not.
3. **Main-study budgets** in the headline protocol are 10..60. The studies here use budgets 10/20/40/60 (groups or judgments); the older Task 3 studies use 10/25/50/75/100 groups.
4. **AUBC** in the project means the difference of the arithmetic mean of checkpoint values (not trapezoid). In this part the analogous summary is "per-seed gain over Random (mean of 5 Random draws) averaged over budgets".
5. No statement in this part is a judgment about annotators; labels are used as given.

## 1. Chronological map of studies

Dates are from file headers/commit context; "labels" = which preference labels were used. All are v1.8 (cleaned, 638 rows) unless stated. Seeds listed are the study seeds.

| # | Study | Question | Data / labels | Seeds | Split | Status |
|---|---|---|---|---|---|---|
| 1 | Original AL program (`AP/pairwise_active_learning_pipeline.py`, `AP/pair_acquisition_methods.py`) | Which pair-acquisition rule gives better type accuracy / reward-model accuracy per label budget | v1.8 pairs (669 raw valid rows / 179 groups; cleaned 638 rows) | 3 to 15 depending on stage | End-to-end fine-tuned ResNet-18, group-level splits | Historical; partly superseded |
| 2 | Task 3a budget-aware protocol (`AP/results/budget_aware_protocol/`) | Pick lr/epochs per encoder and budget using utility-validation accuracy | v1.8, identity-safe SHA-256 split (144 unique identities: 28 test / 28 utility-validation / 88 reference) | 5 seeds x 2 encoders x 5 budgets x 4 LR x 3 epochs = 600 cells | Identity-safe | Complete per `PD/README.md`; see inconsistencies (section 9) |
| 3 | Task 3b/3c (`AP/results/simclr_three_seed_identity_safe_task3/`) | Do AL selectors beat Random on outer-test type accuracy with the chosen schedule | same | 5 seeds | same | Complete (200 cells); no selector established better than Random |
| 4 | Fixed 3-vs-30 epoch comparison (`PD/fixed_3_epoch_vs_30_epoch_*.json`) | Is epoch count a confound | same | 5 seeds (Random vs Uncertainty) | same | Complete; see inconsistency 3 |
| 5 | Protocol diagnostics / encoder screen / bridge (`AP/results/protocol_diagnostics/`) | Lock encoder and lr; compare pairwise-only bridge with Classifier2 | v1.8 | 3 seeds | inner validation only | Complete; bridge partly planned |
| 6 | Budget-curve study (`AP/results/budget_curve_study/`) | Accuracy-vs-budget curves | v1.8 | 5 and 15 seeds | identity-safe | Complete (technical_report.md) |
| 7 | Frozen-encoder head (`PD/frozen_encoder_reward_head.py`, `PD/results/frozen_encoder_task3/`) | Cheap head on cached SimCLR features | v1.8 | task-dependent | split A / B | Infrastructure for 8-11 |
| 8 | Group-unit pair-endpoint study (`PD/results/pair_endpoint_study/`) | Held-out preference endpoint (log-loss/AUC) vs groups revealed | v1.8 pair-disjoint | 35 (42, 79, 123, 202, 303, 400-429) | Split A (image-disjoint test, validation) and Split B (Classifier2-style 20%) | Complete, exploratory |
| 9 | Judgment-unit study, old schedule | Same, but query unit = one (pair, type) judgment | v1.8 | same 35 | A and B, single-shot and sequential | Complete, exploratory (`PD/JUDGMENT_UNIT_RESULTS.md`) |
| 10 | Judgment-unit retuned | Per-budget head schedule recalibration | v1.8 | 35 (+3 calibration seeds 42/79/123) | A and B | Complete (`PD/JUDGMENT_UNIT_RETUNED_RESULTS.md`) |
| 11 | Judgment-unit replication (preregistered) | Do 6 hypotheses replicate on fresh seeds | v1.8 | 500-534 | A and B | Complete (`PD/JUDGMENT_UNIT_REPLICATION_RESULTS.md`), pre-run commit 6b6070dabd57515f49c933ca9499c144f5322637 |
| 12 | Graph-aware selection | Do image-similarity graph rules help | v1.8 | dev 400-409; confirm 410-429 + 42,79,123,202,303; replication 430-459; phase 2 430-449 | A and B | Pre-registered criterion NOT met |
| 13 | New methods 1-7 | V-optimal / Fisher / BALD-decisive on a retuned frozen head | v1.8 | dev 600-629; confirm 700-734, 800-834, 900-934, 1000-1034, 1100-1134, 1200-1234, 1300-1334 | Split A / cross-world | Complete; mixed verdicts |
| 14 | Literature / idea notes (`PD/notes/`) | Six literature rounds, cold-start initial-set study | v1.8 | n/a | n/a | Notes |

Not studied here: `ROOT/TODO_PROMPTS_FOR_REVIEW.md` is a Chinese planning document with four commitments: (1) baselines (completed or cancelled; code in `AP/classification_baselines/`), (2) improve AL, (3) pair graph, (4) metadata fusion (blocked on data). It contains no results.

## 2. Reusable pipeline

### 2.1 Bradley-Terry (BT) reward model
Source: `AP/pairwise_active_learning_pipeline.py` (class `BTModel`, `Config`, `Experiment`), `ROOT/pseudo code.md`.

- Backbone: ResNet-18 (SimCLR-initialised or ImageNet-initialised) with head Linear(512->256) - ReLU - Dropout - Linear(256->5). Output order `TYPE_ORDER` = 1x1, Twinned, c(6x2), sqrt13, HTR. Active heads are indices (0, 2, 3, 4) (Twinned excluded).
- Dropout: code uses `dropout_p=.2`; `pseudo code.md` says 0.1. Both quoted; code is what ran.
- Loss per pair-row (`AP/pairwise_active_learning_pipeline.py`): outcome "1"/"2" -> BT log-loss on r1-r2 of the type's head; "tie" -> |r1-r2|; "not_apply" -> relu(r1)+relu(r2). Each class term is mean(weighted term) x class fraction. Confidence weights: Confident 1.0, Somewhat sure 0.7. Reference-anchor loss weight 0.25; bad-image anchor loss weight 0.10 (relu(r+1)). AdamW weight decay 1e-4, gradient clip 1.0.
- `pseudo code.md` sampling mix: 60% pairwise / 25% ideal anchoring / 15% bad-image; lr 1e-4, batch 16, 30 epochs.
- Original `Experiment.train`: lr 1e-4, configurable epochs, batch 16, shuffled. `AP/resumable_model_training.py` adds epoch-level atomic checkpoints, heartbeat, deadline pause, validation-based early stopping and pre-registered epoch evaluations (used for the Colab queue).

### 2.2 Frozen-encoder head (fast path for sections 3-5)
Source: `PD/frozen_encoder_reward_head.py`.

- Cached SimCLR 512-d features (cache: `PD/results/frozen_encoder_task3/simclr_feature_cache.pt`, 444 images). Head trained full-batch with AdamW on the SUM of per-row losses divided by N; no dropout in training, so the trained head is **order-invariant** (tests: `AP/code_behavior_tests/test_frozen_encoder_order_invariance.py`).
- `train_model(..., rows=...)` lets the judgment-unit study train on exactly the revealed rows.
- Original (group-unit) schedule: `PD/results/pair_endpoint_study/schedule.json`: lr 0.01, 100 steps. Retuned schedule: `PD/results/pair_endpoint_study/schedule_judgment_unit.json`: initial/10/20/40 judgments lr 0.001, 100 steps; 60 judgments lr 0.003, 100 steps (grid lr {1e-3,3e-3,1e-2} x steps {100,300,1000}, seeds 42/79/123, validation log-loss). Rule `schedule_for`: use the smallest calibrated budget >= number of revealed judgments.

### 2.3 Held-out preference endpoint
Source: `PD/pair_preference_endpoint.py`. Decisive rows only (outcome 1 or 2). Metrics: accuracy, BT log-loss (confidence-weighted), AUC, calibrated log-loss (temperature fitted on validation; Split A only).

- Split A = `split_heldout`: 10 initial / 20 validation / 40 test pair groups, image-disjoint between roles; pool 64-77 groups.
- Split B = `split_classifier2_style`: 20% test (34 groups), no validation, pool 99-113 groups.
- Pair-disjoint, not image-disjoint: the same image may appear in an initial pair and in a candidate pair. Source structure: 168 usable pair groups, 521 judgments (Twinned excluded), 284 images, 117 connected components (largest 11 nodes; near-matching graph) (`PD/graph_exploration/*`; `PD/README.md`).

### 2.4 Acquisition functions as implemented
Sources: `AP/pair_acquisition_methods.py`, `AP/pair_acquisition_shared_calculations.py`, `PD/new_pair_strategies.py`, `PD/judgment_unit_strategies.py`, `PD/new_methods_strategies.py`, `AP/monte_carlo_dropout_uncertainty.py`.

| Name | Exact scoring / selection rule as implemented |
|---|---|
| Random | uniform draw of the unit (group or judgment); the study uses the mean of 5 Random draws as the baseline per seed |
| uncertainty (entropy) | entropy of own head Bernoulli p=sigma(r1-r2), probabilities clamped at 1e-7 |
| uncertainty_diversity | robust_unit normalisation (5/95 percentile) of uncertainty plus lambda x robust-normalised min-distance to selected set, lambda = 0.5, greedy. Lambda sweep {0.25, 0.5, 0.75}, 3 seeds, chosen 0.5 (`AP/results/selected_summaries/`) |
| core_set | farthest-first in pair space (a+b)/2 |
| cluster_quota | k-means 20 clusters; quota = max(1, round(budget x |cluster|/total)) top-uncertain per cluster, then fill |
| Cluster-Margin | prefilter min(10 x budget, |C|) lowest-margin |p-0.5|; round-robin over 10 clusters sorted by (size, id) |
| MC-dropout | dropout p=0.2, 10 samples; score = probability variance, or mutual information H[mean p] - mean H[p] |
| fisher_dopt | gain = log(1 + w phi' M^-1 phi), w = p(1-p), ridge 1, greedy rank-one updates; own head only in judgment unit |
| Laplace BALD | s^2 = phi' Sigma phi; draws sigma(logit + s z), 64 samples; score = H[E sigma] - E H[sigma]; greedy with fantasy updates |
| bald_decisive | BALD x P(decisive); P(decisive) from logistic regression (C=0.3) on type one-hot + feature distance + cosine of labelled outcomes; 0.5 if only one class seen |
| deep-ensemble BALD | 8 heads, mutual information across heads, with or without P(decisive) |
| delta_gap | |logit| (smaller = better) |
| delta_ucb | |mu| + beta s, beta = 1 |
| BADGE | gradient embedding (p - 1[p>0.5]) phi, k-means++ |
| core_set_relation | pair vector [(a+b)/2, |a-b|, a*b] z-scored, farthest-first |
| TypiClust, ProbCover, MaxHerding | typicality / coverage; ProbCover delta chosen for 90% coverage |
| graph facility location | kNN 10, similarity exp(-d^2/median d^2) |
| DPP | L_ij = q_i q_j S_ij, greedy MAP |
| FASS | filter 3 x budget most uncertain, then facility location |
| graph cut | trade-off 0.5 |
| DropQuery | half of budget from k-means centroids, half most uncertain |
| image_coverage_uncertainty | uncertainty x (1 + number of unseen images in the pair) |
| `_lf` all-head variants | label-free: type removed, Twinned head zeroed, score aggregated over all active heads |
| vopt_u (new methods) | gain_i = w_i/(1 + w_i phi_i' Sigma phi_i) x sum_j (phi_j' Sigma phi_i)^2, unit target weights, sensitivity=False, ridge 1, greedy rank-one updates, per head |
| vopt_u_inf1 | vopt_u gain x P(decisive) (decisive_v1 model) |
| vopt_htr | vopt_u restricted to HTR (type 4) candidates with fill |
| vopt_hw4 | vopt_u with the HTR-head gain multiplied by 4 |
| random_htr, fisher_htr | Random among HTR candidates; fisher_dopt restricted to HTR |
| NTK vopt, A-opt, quotas, ridge variants | developed on dev seeds only; not better than vopt_u (section 5.8) |

### 2.5 Budget handling, feature caching, resumability, tests
- Group-unit: a query reveals an entire pair group (about 3.1 judgments). Judgment-unit: a query reveals one (pair, type) judgment; budget counts judgments; sequential mode proceeds in rounds of 10; the code asserts `n_revealed == budget` (`PD/judgment_unit_study.py`). Env switches: `JU_SPLIT`, `JU_INITIAL`, `JU_MODE`, `JU_ONLY`, `JU_SCHEDULE`, `JU_RESULTS`. New methods: `NM_INITIAL_GROUPS`, `NM_HALF`, `NM_CROSS` (`PD/new_methods_study.py`).
- Pair-level families: R (row-level, own head), P (pair-level; one judgment per pair, with fall back to a second pass if budget exceeds pairs), L (all-head label-free).
- Resumability: per-seed result files; Colab two-account queue with Drive checkpointing (`ROOT/colab/`, `AP/results/*/COLAB_*.md`).
- Tests (`AP/code_behavior_tests/`): 23 test files. Documented counts: `test_judgment_unit.py` 35 tests (`PD/JUDGMENT_UNIT_RESULTS.md`), `test_new_methods.py` 26 tests (`PD/NEW_METHODS_RESULTS.md`), 163 total tests at the time of the judgment-unit result and 175 after the retuned study (`PD/JUDGMENT_UNIT_RETUNED_RESULTS.md`). Tests worth noting: every strategy obeys judgment-unit invariants on real data (budget-distinct, reproducible, outcome-blind); pair-level rules reveal one judgment per pair; an unselected judgment of a selected pair is not trained on; order-invariance of the frozen head; graph selection independent of candidate order; MC-dropout keeps BatchNorm in eval; the Stage-1/2 selection-benchmark manifests have the claimed cell counts (60 missing cells, 250 cells; 30 and 25 jobs for MC and Cluster-Margin).

## 3. Judgment-unit study

### 3.1 Design
Source: `PD/JUDGMENT_UNIT_RESULTS.md`, `PD/JUDGMENT_UNIT_RETUNED_RESULTS.md`.
- 35 seeds (42, 79, 123, 202, 303, 400-429); budgets 10/20/40/60 judgments; 2 splits (A, B) x 2 modes (single-shot, sequential) = 23,520 cells; 42 strategy names per seed (32 variants + Random + random_pair_type + legacy group-unit methods).
- Primary outcomes: BT log-loss, AUC; secondary: accuracy and calibrated log-loss. Statistic: per-seed gain over Random (mean of 5 draws) averaged over budgets; Wilcoxon signed-rank across seeds; Holm correction within table; Friedman omnibus.
- Pool sizes (`PD/JUDGMENT_UNIT_RESULTS.md`): A_groups initial 30.5 judgments (range 14-38), pool 220.3 judgments / 70.8 pairs, test 63.3 decisive rows; B_groups initial 30.2, pool 329.2 judgments / 106.3 pairs, test 53.5 decisive rows.

### 3.2 Old-schedule results (lr 0.01, 100 steps)
Source: `PD/JUDGMENT_UNIT_RESULTS.md`.

Random levels (split A, single-shot): log-loss 0.666 / 0.634 / 0.552 / 0.496 at 10/20/40/60; AUC 0.876 / 0.884 / 0.895 / 0.902. Initial-only log-loss 0.715, AUC 0.872 (split A).

Holm-significant primary results:

| Table | Method | Metric | Gain vs Random | Holm p |
|---|---|---|---|---|
| B sequential | all-head cluster-quota | log-loss | +0.074 (80% of seeds) | <0.001 |
| B sequential | deep-ensemble BALD x P(decisive) | AUC | +0.014 | 0.023 |
| B single | DPP | log-loss | -0.104 | 0.003 |
| (all-head) | uncertainty | AUC | -0.026 | <0.001 |
| (all-head) | MC-dropout MI | AUC | -0.014 | 0.040 |

Secondary accuracy (Holm-significant): ensemble BALD x P(decisive) A single +0.015 (p 0.002), A sequential +0.020, B sequential +0.022; Fisher D-opt A sequential +0.024, B sequential +0.020. Earlier group-unit winners (Laplace BALD / BALD x P(decisive) in A single; core-set in B) were not significant in this unit. Uncertainty-based picks were decisive only 28-31% of the time versus 50% for Random (decisive share). Sensitivity with random initial set (20 seeds): nothing Holm-significant; Spearman between rankings of strategies from -0.01 to 0.63 (log-loss) and 0.47-0.74 (AUC).

### 3.3 Retuned schedule
Source: `PD/JUDGMENT_UNIT_RETUNED_RESULTS.md`.
- Validation log-loss prefers lr 0.001 / 100 steps at every budget except 60 (lr 0.003 / 100 steps: 0.286 vs 0.316). A 15-batch stability check prefers lr 0.001 even at 60 (0.296 vs 0.315); the originally chosen rule was kept. Hence the 60-judgment setting is plausibly noise; Random log-loss is non-monotone at 60.
- Random log-loss (A single): 0.528 / 0.493 / 0.443 / 0.464. Initial-only log-loss 0.563 (A) / 0.513 (B) versus old 0.715 / 0.667.
- Count of Holm-significant primary hits: old 6 (2 better than Random), retuned 18 (15 worse than Random, 3 better; the 3 better are BALD x P(decisive)).
- Changes: all-head cluster-quota B sequential log-loss +0.074 -> +0.021 (Holm 1.0); ensemble BALD x P(decisive) AUC +0.014 -> +0.006; DPP -0.104 -> -0.040 (Holm 0.053); uncertainty family worse in B single (image-coverage -0.051, p 0.007; uncertainty -0.043, p 0.002; all-heads -0.045, p 0.002); BALD x P(decisive) calibrated log-loss A single +0.022 (Holm 0.025), A sequential +0.057 (0.019), AUC B sequential +0.017 (0.020).
- Spearman between old-schedule and retuned strategy rankings (pooled): log-loss +0.58, calibrated log-loss +0.55, AUC +0.80, accuracy +0.84. Tests: 175 pass. The sensitivity with random initial set was not repeated under the retuned schedule.

### 3.4 Replication preregistration and result
Sources: `PD/JUDGMENT_UNIT_REPLICATION_PREREGISTRATION.md` (pre-run commit 6b6070dabd57515f49c933ca9499c144f5322637), `PD/JUDGMENT_UNIT_REPLICATION_RESULTS.md`. Seeds 500-534, old schedule, 18 tests with Holm.

| Hypothesis | Content | Result | Verdict |
|---|---|---|---|
| H1 | all-head cluster-quota improves B sequential log-loss | +0.044, Holm 0.110 (main study +0.074) | NOT replicated |
| H2 | ensemble BALD x P(decisive) B sequential AUC | +0.014, Holm 0.019 | Replicated |
| H3 | accuracy gains, 12 estimates | 11/12 pass; ensemble BALD A single +0.008 Holm 0.237 fails (BALD x P(decisive) 4/4, Fisher 4/4, ensemble BALD 3/4) | Not replicated as stated |
| H4 | core-set B | B single +0.002 (0.358), B sequential +0.029 (0.237) | NOT replicated |
| H5 | DPP bad / all-head uncertainty bad | DPP -0.035 (0.237) not; all-head uncertainty AUC -0.015 (0.015) yes | Not replicated overall |
| H6 | plain uncertainty not better than Random | all 8 estimates -0.003 to -0.039 | Supported |

Pooled 70 seeds (post hoc): H1, H2, H3, H5 pass; H4 not (core-set B single +0.015, p 0.092). Ranking Spearman main vs new seeds: log-loss 0.03 / 0.34 / 0.36 / 0.65 (per table), accuracy 0.64-0.89.

## 4. Group-unit pair-endpoint study
Sources: `PD/results/pair_endpoint_study/single_all_report.txt`; `code/ACADEMIC_REPORT_DRAFT.md` sections 5.12-5.13 (outside this slice).

Split A single-shot, 35 seeds, Random log-loss 0.600 / 0.494 / 0.406 / 0.356 and AUC 0.883 / 0.902 / 0.921 / 0.934 at 10/20/40/60 groups; initial-only 0.715 (AUC 0.872). Holm-significant gains: Laplace BALD +0.038 (p 0.022; AUC +0.010, p 0.031); BALD x P(decisive) +0.038 (p 0.026; AUC +0.010, p 0.027); cluster-quota +0.038 (0.033); DPP +0.028 (0.047); graph cut -0.058 (0.047). Sequential A: nothing significant except graph cut -0.049 (0.015). Split B (mean 53.5 decisive test rows): single-shot core-set +0.052 (Holm 0.012), sequential core-set +0.053 (0.009). An alternative schedule (lr 0.003 / 300 steps) changes the log-loss ranking. Initial-set study: farthest-first initial set gives raw log-loss 0.567 vs default 0.715, but calibrated log-loss is the same (`PD/notes/literature_and_new_strategy_ideas.md`).

## 5. New-methods preregistrations 1-7

Sources: `PD/NEW_METHODS_PREREGISTRATION.md` and `_2` to `_7`, `PD/NEW_METHODS_RESULTS.md`, `PD/results/new_methods/{CONFIRMATORY_TABLES,CONFIRM6_TABLE,CONFIRM7_TABLE,BOOTSTRAP_CIS}.md`, `ROOT/NEW_METHODS_LOG.md`. The generated tables (`new_methods_final_tables.py`) are canonical; the log has a few small discrepancies (section 9). Pre-run commits: prereg1 feae75786bd91d4a6be51f77de5670b8e2859875; prereg2 1c0b606a8cdb11eafcec715be212d44fcfd20be3; prereg3 36777ecaff2f450c792ef2757a26dd29788b5209; prereg4 7fc1a3399202aba142733efc75c6483d52cfa202; prereg5 6ab6cf5b4e7440581c82301374042a9e0d8195be; prereg6 0f006f441ff5ba969da70014a29e52bbf855786e; prereg7 95fea602b6cce31912d503c98750603ff0d0b82c.

Common design: dev seeds 600-629 (all tuning and design decisions); confirmation seeds disjoint and fresh per preregistration; frozen SimCLR head (retuned schedule lr 0.001 x 100 steps unless stated); judgment-unit unit of acquisition; Wilcoxon signed-rank on per-seed gain over Random, Holm within each preregistration; primary metrics log-loss, AUC, accuracy.

Development evidence (seeds 600-629, `PD/NEW_METHODS_RESULTS.md`): vopt_u AUC +0.0089, accuracy +0.0167, log-loss +0.0172. Under the old schedule the gain vanishes (AUC +0.0007, accuracy +0.0042; vopt_u_inf1 +0.0055 / +0.0082). Oracle ceiling: log-loss +0.16 to +0.20, accuracy +0.04 to +0.05. Observable-feature correlations with usefulness |rho| <= 0.06. Knowledge of decisiveness is worthless as a selection signal; picks are decisive 0.49-0.52 vs Random 0.51-0.52. NTK vopt, A-optimality, quotas and ridge variants were not better. Gain decays with label-set size: cold start 10 random: accuracy +0.019; 10 groups +0.017; 20 groups +0.007; 40 groups +0.001; 60 groups -0.003. Schedule scan lr x steps: lr 0.01-0.1 similar; lr 1.0 gone.

### 5.1 Preregistration 1 (confirm seeds 700-734, Holm over 6)
vopt_u: log-loss +0.0074 (Holm 0.74), AUC +0.0058 (0.13), accuracy +0.0095 (0.0004). vopt_u_inf1: +0.0046 (0.74) / +0.0049 (0.18) / +0.0114 (0.0002). Preregistered verdict: "partly" (accuracy significant, primary AUC/log-loss not). Bootstrap CI in `BOOTSTRAP_CIS.md`: vopt_u AUC [+0.0014, +0.0105] excludes zero despite Holm 0.13.

### 5.2 Preregistration 2 (800-834, Holm over 8)
All 8 significant. vopt_u: AUC +0.0127 (0.0004), accuracy +0.0167 (<0.0001), log-loss +0.0349. vopt_u_inf1: AUC +0.0116 (0.0013), accuracy +0.0156, log-loss +0.0250. fisher_dopt: AUC +0.0071 (0.0164), accuracy +0.0160 (0.0001), log-loss +0.0017 (not significant). bald_decisive: AUC +0.0098 (0.0013), accuracy +0.0153, log-loss +0.0215. Pooled 700-834 (post hoc): vopt_u AUC +0.0093, accuracy +0.0131, log-loss +0.0211 (p 0.002).

### 5.3 Preregistration 3, cold start (900-934, Holm over 12)
All significant (log-loss / AUC / accuracy): vopt_u +0.0554 / +0.0180 / +0.0188; vopt_u_inf1 +0.0608 / +0.0203 / +0.0238; fisher_dopt +0.0378 / +0.0172 / +0.0211; bald_decisive +0.0561 / +0.0193 / +0.0193.

### 5.4 Preregistration 4, HTR focus (1000-1034)
vopt_htr vs Random: HTR accuracy +0.0705, HTR AUC +0.0775 (33 seeds), HTR log-loss +0.2499. vs random_htr (Holm): +0.0206 (0.0008) / +0.0112 (0.0123) / +0.0428 (<0.0001). fisher_htr vs Random +0.0662 / +0.0753 / +0.2347; vs random_htr +0.0164 (0.0051) / +0.0090 (0.0183) / +0.0276 (0.0090). Cost to other types (vopt_htr): c(6x2) -0.030, 1x1 -0.015, sqrt13 -0.005; all-type accuracy +0.002.

### 5.5 Preregistration 5, priority weight (1100-1134, Holm over 5, all <0.0001)
vopt_hw4 vs Random: HTR accuracy +0.0669, HTR AUC +0.0579, HTR log-loss +0.1826, overall accuracy +0.0163, overall AUC +0.0138. Secondary: log-loss +0.0322, sqrt13 +0.0093, c(6x2) +0.0091, 1x1 -0.0019. vs vopt_u: HTR accuracy +0.0185, HTR AUC +0.0143, HTR log-loss +0.0544.

### 5.6 Preregistration 6, cross-world (1200-1234, Holm over 12; `CONFIRM6_TABLE.md`)
vopt_u: log-loss +0.0167 (0.0029), AUC +0.0067 (0.0019), accuracy +0.0133 (<0.0001). vopt_u_inf1: +0.0205 / +0.0088 / +0.0170. fisher_dopt: log-loss +0.0052 (0.163, n.s.), AUC +0.0046 (0.0341), accuracy +0.0075 (0.0052). bald_decisive: log-loss +0.0190 (0.0076), AUC +0.0064 (0.0068), accuracy +0.0146. Directional split: direction 1 (H1 to H2) vopt_u AUC +0.0021 (p 0.1225); direction 2 +0.0112 (<0.0001). UNCLEAR: the exact definition of "H1/H2" worlds should be read from `PD/NEW_METHODS_PREREGISTRATION_6.md`.

### 5.7 Preregistration 7, gentle schedule (1300-1334, lr 0.0003 x 100 steps, Holm over 12, all <0.0001; `CONFIRM7_TABLE.md`)
vopt_u log-loss +0.0444 / AUC +0.0212 / accuracy +0.0210; vopt_u_inf1 +0.0382 / +0.0193 / +0.0205; fisher_dopt +0.0317 / +0.0149 / +0.0174; bald_decisive +0.0276 / +0.0150 / +0.0152. Absolute levels: Random 0.423 log-loss / 0.900 AUC / 0.829 accuracy; vopt_u 0.378 / 0.921 / 0.850.

### 5.8 Summary of the new-methods verdicts
| Prereg | Seeds | Outcome |
|---|---|---|
| 1 | 700-734 | Partly met: accuracy significant, AUC/log-loss not after Holm |
| 2 | 800-834 | Met (all 8 significant) |
| 3 | 900-934 | Met (cold start, all 12 significant) |
| 4 | 1000-1034 | Met for HTR, at a cost on other types |
| 5 | 1100-1134 | Met (all 5 <0.0001) |
| 6 | 1200-1234 | Met for vopt_u, vopt_u_inf1, bald_decisive; fisher_dopt log-loss not significant |
| 7 | 1300-1334 | Met (all 12 <0.0001) |

Reading note: effect sizes are small (AUC +0.006 to +0.021) and depend on the retuned/gentle head schedule; under the old schedule the gain vanishes.

## 6. Graph-aware selection exploration
Sources: `PD/graph_exploration/{GRAPH_PLAN,DESIGN_AND_LITERATURE,AUTONOMOUS_RUN_LOG,confirm_narrative,replication_narrative,GPU_TASKS_FOR_USER,notes_graph_literature_round}.md`, `PD/results/judgment_unit_study/graph_report_section.md`.

- Graph structure: nodes = images; 117 connected components, largest 11 nodes; near-matching graph (so graph signals are local).
- First-generation graph rules (35 seeds): nothing Holm-significant vs Random except the shuffled control graph_core_set in B sequential (+0.056, Holm 0.013); centrality A single +0.034 (Holm 0.106) / A sequential +0.048 (0.083); bridge worse in B single (-0.066, 0.007). Signal test AUC: raw features 0.941, smoothed 0.938-0.940, spectral 0.909.
- Typed rules: DEV (seeds 400-409): coverage_unc +0.108 / +0.138 / +0.029 / +0.091 (A single / A sequential / B single / B sequential).
- CONFIRM (25 seeds): preregistered criterion NOT met. typed_decisive_coverage B single +0.062 (Holm 0.014), B sequential +0.083 (Holm 0.002), A -0.007 / -0.010; coverage_unc -0.002 / -0.008 / +0.002 / +0.050; the shuffled control did as well.
- Replication, seeds 430-459, split B: typed rule +0.042 (Holm 0.059) / +0.030 (0.39); controls: type-only +0.038 / +0.038, shuffled +0.060 / +0.034.
- Phase 2, seeds 430-449: +0.039 / +0.019 / +0.041 / +0.042 (Holm 0.26 / 0.43 / 0.29 / 0.43): NOT met. The probcover variant was dropped.
- Dev winner's curse: Random log-loss 0.648 in dev vs 0.548 in confirm.
- Hidden risk: the document merges duplicated "Round 3 DEV" and "FROZEN CANDIDATES" sections from two conversations (UNCLEAR which is authoritative; the later narrative files agree with the numbers above).

## 7. Task 3 family, budget-curve, calibration, protocol-bridge audit

### 7.1 Task 3a (budget-aware protocol)
Source: `AP/results/budget_aware_protocol/`, `PD/README.md`. 5 seeds x 2 encoders x 5 budgets x 4 learning rates x 3 epoch settings = 600 cells. Best per (encoder, budget) by mean utility-validation accuracy (computed from `validation_calibration_summary.csv`):

| Budget | ImageNet best | accuracy | SimCLR best | accuracy |
|---|---|---|---|---|
| 10 | lr 1e-4, 30 ep | 0.5667 | lr 1e-4, 30 ep | 0.4933 |
| 25 | lr 3e-4, 10 ep | 0.6733 | lr 3e-4, 30 ep | 0.5333 |
| 50 | lr 3e-4, 10 ep | 0.6067 | lr 3e-4, 30 ep | 0.7067 |
| 75 | lr 3e-4, 30 ep | 0.6867 | lr 3e-4, 10 ep | 0.5133 |
| 100 | lr 3e-4, 30 ep | 0.7267 | lr 1e-4, 30 ep | 0.7000 |

Earlier 3-seed SimCLR Task 3b schedule (ACADEMIC_REPORT_DRAFT section 5.8): 10 -> 30 ep lr 3e-4; 25 -> 10 ep; 50 -> 30 ep; 75 -> 10 ep; 100 -> 10 ep.

### 7.2 Task 3c (strategy comparison)
Source: `AP/results/simclr_three_seed_identity_safe_task3/`. 8 strategies x 5 budgets x 5 seeds = 200 cells; outer-test accuracy 0.4-0.7 (28-image outer test). Random: 0.507 / 0.536 / 0.536 / 0.664 / 0.679 at 10/25/50/75/100. No strategy is established better than Random; at budget 100 all strategies use the identical 100 groups; training is order dependent; frozen-NN baseline 0.871 +/- 0.041. Stage-1 historical selector curve (5 seeds, 50 initial / 120 candidate groups, epoch 3, lr 1e-4): leaders Random at 10 (0.413), uncertainty at 25 (0.440), cluster-quota at 50 (0.460), uncertainty+diversity at 75 (0.513), uncertainty at 100 (0.647 +/- 0.202).

### 7.3 Fixed 3-vs-30 epoch comparison
5 seeds, Random vs Uncertainty, registered grid of 60 cells (`AP/code_behavior_tests/test_fixed_epoch_single_shot_comparison.py`). Example: Random at 25 budget 0.214 (3 epochs) -> 0.564 (30 epochs); 30 epochs better at budgets >= 25. Frozen-encoder task 3: type accuracy not discriminating (anchors alone 0.848 +/- 0.038).

### 7.4 Encoder screen, protocol diagnostics, 15-seed extension
Encoder screen (3 seeds): ImageNet vs SimCLR Random 0.556 vs 0.389; uncertainty 0.611 vs 0.300; locked encoder ImageNet, locked lr 3e-4 (`AP/results/protocol_diagnostics/`). 15-seed budget-100 extension (`AP/extend_budget_100_comparison_to_15_seeds.py`): Random 0.46, uncertainty 0.522, uncertainty_diversity 0.489, core_set 0.422, cluster_diverse 0.427; paired mean differences vs Random: uncertainty +0.062, unc+div +0.029, core_set -0.038, cluster_diverse -0.033.

### 7.5 Classifier2 bridge / compatibility audit
Pairwise-only bridge accuracy 0.8235 (28/34, 30 epochs) versus current pipeline 0.8321 (total 137, 3 epochs) (`AP/results/protocol_diagnostics/*bridge*`). `compatibility_audit.md` only states the bridge as planned. Bridge manifest: shared 179 groups / 669 rows; `bridge_run_manifest`: 143 train / 36 test groups, while the comparison CSV totals 34 (28/34). UNCLEAR: 36 vs 34 test groups (section 9).

## 8. Negative and null results (explicit list)

1. Task 3c: no selector established better than Random on outer-test type accuracy (`AP/results/simclr_three_seed_identity_safe_task3/`).
2. Judgment unit, old schedule: uncertainty-family selectors not better than Random; all-head uncertainty AUC -0.026 (<0.001); DPP B single -0.104 (0.003) (`PD/JUDGMENT_UNIT_RESULTS.md`).
3. Retuned schedule: 15 of the 18 Holm-significant results are worse than Random (`PD/JUDGMENT_UNIT_RETUNED_RESULTS.md`).
4. Replication: H1 (cluster-quota), H4 (core-set), H5 (DPP) not replicated; H6 plain uncertainty supported (`PD/JUDGMENT_UNIT_REPLICATION_RESULTS.md`).
5. First-gen graph rules: nothing significant vs Random except the shuffled control; bridge rule worse (-0.066).
6. Typed graph rules: CONFIRM, replication and phase 2 criteria not met; shuffled and type-only controls as good.
7. Prereg 1: primary metrics not significant after Holm.
8. Prereg 6: fisher_dopt log-loss not significant (Holm 0.163); direction 1 vopt_u AUC +0.0021 (p 0.1225) not significant.
9. Old schedule: new-method gains vanish (AUC +0.0007, accuracy +0.0042).
10. NTK vopt, A-opt, quotas, ridge variants: not better than vopt_u (dev only).
11. Decisive-knowledge: worthless for selection.
12. Group unit: graph cut is worse than Random (-0.058 / -0.049).
13. Stage-1 / budget-100 evidence: core_set -0.038 and cluster_diverse -0.033 vs Random.
14. Initial-set study: farthest-first initial set improves raw but not calibrated log-loss.

## 9. Inconsistencies and UNCLEAR items

1. **Dataset version** is not stored in manifests (section 0).
2. **Seed collision** 430-459 vs reserved 430-461 (section 0).
3. **Task 3a status:** `PD/study_description.md` says "583 of 600 cells tracked, 17 Account 4 cells remaining; no Task 3b/3c result exists"; `PD/README.md` says "All 600 cells complete, Task 3b written"; `PD/results/README.md` says 583/600 cells. `PD/README.md` also says the fixed 3-vs-30 results are "pending", yet result CSVs and ACADEMIC_REPORT section 5.9 exist (5 seeds; registered as 3 seeds in the README).
4. **Task 3a size:** ACADEMIC_REPORT section 5.8 = 180 cells (3 seeds, SimCLR only) vs README = 600 cells (5 seeds, two encoders).
5. **NEW_METHODS_RESULTS.md** header lists preregistrations 1-6 but the body includes 7; ACADEMIC_REPORT section 5.15 says "five pre-registration files".
6. **NEW_METHODS_LOG.md vs generated tables:** CONFIRMATION 4: fisher_htr vs Random HTR AUC log +0.0715 vs table +0.0753; vopt_htr vs random_htr HTR AUC log +0.0111 (Holm 0.009) vs table +0.0112 (Holm 0.0123). Tables are canonical.
7. **Stage-1 manifest** lists budgets 10, 25, 50, 75 and 3 selectors (reused evidence for the rest and budget 100) vs documents claiming budgets 10-100 and five selectors. UNCLEAR.
8. **Bridge** 36 vs 34 test groups; v1.8 179 groups raw vs 168 usable.
9. **Dropout** 0.2 (code) vs 0.1 (`pseudo code.md`).
10. **Slides vs data:** narrative says 669 pairs / about 300 images; data say 638 rows / 168 groups / 284 images.
11. **Section numbering:** the judgment-unit documents refer to "section 5.14" of the academic report; its numbering differs.
12. Legacy folders (`AP/results/earlier_explorations/legacy_documentation/`) were listed, not read; treat as legacy.

## 10. Status table

| Study | Type | Complete | Superseded |
|---|---|---|---|
| Original AL program, Task 3a/3b/3c | exploratory/confirmatory mixed | Yes (see inconsistency 3) | Partly by judgment-unit design |
| Group-unit endpoint | exploratory | Yes | Yes by judgment unit |
| Judgment unit (old) | exploratory | Yes | Yes by retuned |
| Judgment unit (retuned) | exploratory | Yes | no |
| Replication prereg | confirmatory | Yes | no |
| Graph exploration | dev + confirmatory | Yes | probcover variant dropped |
| New methods 1-7 | confirmatory | Yes | no |
| Metadata fusion | planned | No (blocked on data) | n/a |

## 11. Where each number lives (paths)

| Topic | Path |
|---|---|
| Judgment-unit old tables | `PD/JUDGMENT_UNIT_RESULTS.md` |
| Retuned calibration and tables | `PD/JUDGMENT_UNIT_RETUNED_RESULTS.md`, `PD/results/pair_endpoint_study/schedule_judgment_unit.json` |
| Replication verdicts | `PD/JUDGMENT_UNIT_REPLICATION_RESULTS.md` |
| New-methods tables | `PD/results/new_methods/CONFIRMATORY_TABLES.md`, `CONFIRM6_TABLE.md`, `CONFIRM7_TABLE.md`, `BOOTSTRAP_CIS.md` |
| New-methods narrative and log | `PD/NEW_METHODS_RESULTS.md`, `ROOT/NEW_METHODS_LOG.md` |
| Graph | `PD/graph_exploration/*.md`, `PD/results/judgment_unit_study/graph_report_section.md` |
| Group-unit endpoint | `PD/results/pair_endpoint_study/single_all_report.txt` |
| Task 3a | `AP/results/budget_aware_protocol/` |
| Task 3b/3c | `AP/results/simclr_three_seed_identity_safe_task3/` |
| Budget curve | `AP/results/budget_curve_study/technical_report.md` |
| Selected summaries (lambda sweep) | `AP/results/selected_summaries/` |
| Encoder screen / bridge | `AP/results/protocol_diagnostics/` |
| Tests | `AP/code_behavior_tests/` |
| Logs and notebooks | `ROOT/logs/` (chain1.log, confirm2_A.log ... confirm7_B.log, dev_*.log), `ROOT/colab/` (copy_seed202_task3c.ipynb, copy_task3c_cells_from_drive.py, run_experiments_colab.ipynb) |

## Appendix A. Full retuned-calibration and old-vs-retuned tables (copied from `PD/JUDGMENT_UNIT_RETUNED_RESULTS.md`)

All numbers in this appendix are from `PD/JUDGMENT_UNIT_RETUNED_RESULTS.md`, sections 2 and 4. Calibration used Split A validation only; seeds 42, 79, 123; training rows = judgments of the 10 initial groups (about 30) plus a deterministic random batch of `budget` pool judgments; evaluation on the 20 validation groups; selection metric = mean validation decisive confidence-weighted BT log-loss; tie-break lower log-loss, then fewer steps, then lower lr. Split B has no validation set and reuses the Split A schedule.

### A.1 Mean validation log-loss (3 seeds, one batch each)

| lr | steps | initial rows | 10 | 20 | 40 | 60 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.001 | 100 | 0.501 | 0.507 | 0.376 | 0.307 | 0.316 |
| 0.001 | 300 | 0.530 | 0.634 | 0.454 | 0.415 | 0.302 |
| 0.001 | 1000 | 0.635 | 0.856 | 0.614 | 0.570 | 0.304 |
| 0.003 | 100 | 0.602 | 0.698 | 0.480 | 0.368 | 0.286 |
| 0.003 | 300 | 0.607 | 0.758 | 0.538 | 0.593 | 0.334 |
| 0.003 | 1000 | 0.763 | 0.910 | 0.669 | 0.635 | 0.358 |
| 0.01 | 100 | 0.755 | 0.750 | 0.568 | 0.549 | 0.331 |
| 0.01 | 300 | 0.588 | 0.787 | 0.693 | 0.599 | 0.401 |
| 0.01 | 1000 | 0.521 | 1.076 | 0.626 | 0.599 | 0.346 |

Best cell per column: lr 0.001/100 steps for initial rows, 10, 20, 40; lr 0.003/100 steps for 60 (0.286).

### A.2 Stability check (not used for selection; 15 batches per cell), validation log-loss

| lr | steps | initial rows | 10 | 20 | 40 | 60 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.001 | 100 | 0.501 | 0.456 | 0.400 | 0.311 | 0.296 |
| 0.001 | 300 | 0.530 | 0.487 | 0.495 | 0.358 | 0.354 |
| 0.001 | 1000 | 0.635 | 0.570 | 0.633 | 0.489 | 0.501 |
| 0.003 | 100 | 0.602 | 0.540 | 0.505 | 0.336 | 0.315 |
| 0.003 | 300 | 0.607 | 0.545 | 0.605 | 0.446 | 0.407 |
| 0.003 | 1000 | 0.763 | 0.612 | 0.758 | 0.601 | 0.527 |
| 0.01 | 100 | 0.755 | 0.572 | 0.602 | 0.388 | 0.362 |
| 0.01 | 300 | 0.588 | 0.555 | 0.662 | 0.485 | 0.419 |
| 0.01 | 1000 | 0.521 | 0.696 | 0.727 | 0.593 | 0.534 |

The source document states that lr 0.001/100 is best at every budget in this check including 60, that the 3e-3 choice at 60 judgments "is probably noise", and that the pre-specified rule was kept.

### A.3 Random's level by budget (mean over 35 seeds)

| Split | condition | metric | schedule | 10 | 20 | 40 | 60 |
|---|---|---|---|---:|---:|---:|---:|
| A | single | log-loss | old | 0.666 | 0.634 | 0.552 | 0.496 |
| A | single | log-loss | new | 0.528 | 0.493 | 0.443 | 0.464 |
| A | single | AUC | old | 0.876 | 0.884 | 0.895 | 0.902 |
| A | single | AUC | new | 0.871 | 0.882 | 0.898 | 0.904 |
| A | single | accuracy | old | 0.811 | 0.820 | 0.829 | 0.829 |
| A | single | accuracy | new | 0.796 | 0.811 | 0.825 | 0.832 |
| A | sequential | log-loss | old | 0.659 | 0.615 | 0.556 | 0.508 |
| A | sequential | log-loss | new | 0.523 | 0.486 | 0.447 | 0.456 |
| A | sequential | AUC | old | 0.878 | 0.882 | 0.893 | 0.900 |
| A | sequential | AUC | new | 0.875 | 0.883 | 0.897 | 0.904 |
| B | single | log-loss | old | 0.596 | 0.547 | 0.527 | 0.470 |
| B | single | log-loss | new | 0.458 | 0.432 | 0.417 | 0.420 |
| B | single | AUC | old | 0.881 | 0.889 | 0.894 | 0.905 |
| B | single | AUC | new | 0.891 | 0.900 | 0.905 | 0.911 |
| B | sequential | log-loss | old | 0.627 | 0.607 | 0.560 | 0.514 |
| B | sequential | log-loss | new | 0.482 | 0.463 | 0.427 | 0.450 |
| B | sequential | AUC | old | 0.875 | 0.880 | 0.889 | 0.898 |
| B | sequential | AUC | new | 0.886 | 0.892 | 0.903 | 0.905 |

(Accuracy rows for A sequential and B are in the source file at lines 114-127.)

### A.4 Initial rows only (no acquired judgment), test metrics, mean over 35 seeds

| Split | schedule | log-loss | AUC | accuracy |
|---|---|---:|---:|---:|
| A | old | 0.715 | 0.872 | 0.813 |
| A | new | 0.563 | 0.866 | 0.798 |
| B | old | 0.667 | 0.865 | 0.804 |
| B | new | 0.513 | 0.872 | 0.812 |

### A.5 Per-table counts of Holm-significant variants (of 32) and rank agreement, old vs retuned

| Table | metric | Holm<0.05 old | Holm<0.05 retuned | both | Spearman rho (old vs retuned) |
|---|---|---:|---:|---:|---|
| A single | log-loss | 0 | 0 | 0 | +0.36 (0.044) |
| A single | cal. log-loss | 0 | 1 | 0 | +0.55 (0.001) |
| A single | AUC | 0 | 0 | 0 | +0.76 |
| A single | accuracy | 2 | 3 | 2 | +0.87 |
| A sequential | log-loss | 0 | 0 | 0 | +0.28 (0.124) |
| A sequential | cal. log-loss | 0 | 1 | 0 | +0.59 |
| A sequential | AUC | 0 | 2 | 0 | +0.74 |
| A sequential | accuracy | 5 | 2 | 2 | +0.85 |
| B single | log-loss | 1 | 5 | 0 | +0.77 |
| B single | AUC | 3 | 7 | 3 | +0.83 |
| B single | accuracy | 2 | 0 | 0 | +0.73 |
| B sequential | log-loss | 1 | 0 | 0 | +0.67 |
| B sequential | AUC | 1 | 2 | 0 | +0.74 |
| B sequential | accuracy | 5 | 3 | 1 | +0.86 |

Friedman omnibus (retuned; log-loss / calibrated log-loss / AUC): A single chi2 = 35.0 (p 0.33) / 50.1 (0.022) / 72.5 (<0.001); A sequential 51.7 (0.015) / 116.3 (<0.001) / 90.8 (<0.001); B single 74.2 (<0.001) / n.a. / 98.7 (<0.001); B sequential 93.9 (<0.001) / n.a. / 127.1 (<0.001). The source notes the old log-loss Friedman p values were 0.64, 0.005, <0.001, 0.004. `random_pair_type` vs Random (log-loss gain, outside the Holm family): A single +0.010 (p 0.037), A sequential +0.020 (p 0.070), B single -0.006 (p 0.57), B sequential +0.016 (p 0.18).

### A.6 Cell accounting (retuned run)
4 runs x 35 seeds x 42 strategy names x 4 budgets = 23,520 strategy-budget cells (5,880 per run) in 5,950 files plus 70 manifests; 35/35 seeds complete; every cell revealed exactly `budget` judgments (asserted). Verification script `judgment_unit_verify.py` reproduced stored test log-loss/AUC/accuracy to 6 decimals for Split A seed 42 (single-shot Laplace BALD at 40, sequential Fisher D-optimal at 60, single-shot Random at 20) and re-derived pools and initial sets from the manifest, confirming no validation/test image is reachable from the labelled set or the pool. Whole `code_behavior_tests` folder: 175 passed.

### A.7 Selected retuned Holm-significant rows (verbatim values)

| Table | metric | variant | old gain (Holm p) | retuned gain (Holm p) |
|---|---|---|---|---|
| A single | cal. log-loss | BALD x P(decisive) | -0.003 (1.000) | +0.022 (0.025) |
| A single | accuracy | Deep-ensemble BALD x P(decisive) | +0.015 (0.002) | +0.019 (0.001) |
| A single | accuracy | BALD x P(decisive) | +0.009 (0.969) | +0.017 (0.049) |
| A single | accuracy | Deep-ensemble BALD (8 heads) | +0.012 (0.039) | +0.016 (0.011) |
| A sequential | cal. log-loss | BALD x P(decisive) | +0.035 (1.000) | +0.057 (0.019) |
| A sequential | AUC | Uncertainty, all heads | -0.012 (0.331) | -0.017 (0.035) |
| A sequential | accuracy | Fisher D-optimal | +0.024 (<0.001) | +0.016 (0.121) |
| A sequential | accuracy | Deep-ensemble BALD x P(decisive) | +0.020 (0.002) | +0.017 (0.006) |
| A sequential | accuracy | Image-coverage uncertainty | +0.013 (0.040) | +0.014 (0.009) |
| B single | log-loss | DPP | -0.104 (0.003) | -0.040 (0.053) |
| B single | log-loss | Image-coverage uncertainty | -0.069 (0.243) | -0.051 (0.007) |
| B single | log-loss | Uncertainty, all heads | -0.049 (0.102) | -0.045 (0.002) |
| B single | log-loss | Uncertainty | -0.047 (0.369) | -0.043 (0.002) |
| B single | AUC | Uncertainty, all heads | -0.026 (<0.001) | -0.021 (<0.001) |
| B single | AUC | MC-dropout MI, all heads | -0.014 (0.040) | -0.016 (0.003) |
| B sequential | log-loss | Cluster-quota uncertainty, all heads | +0.074 (<0.001) | +0.021 (1.000) |
| B sequential | AUC | BALD x P(decisive) | +0.012 (0.227) | +0.017 (0.020) |
| B sequential | AUC | Deep-ensemble BALD x P(decisive) | +0.014 (0.023) | +0.006 (1.000) |
| B sequential | accuracy | BALD x P(decisive) | +0.016 (0.117) | +0.027 (<0.001) |
| B sequential | accuracy | Deep-ensemble BALD x P(decisive) | +0.022 (0.001) | +0.016 (0.019) |
| B sequential | accuracy | Uncertainty + diversity | +0.014 (0.398) | +0.016 (0.003) |

Note on the count: the source states 6 old and 18 retuned primary Holm-significant hits (primary = log-loss, calibrated log-loss, AUC); the accuracy rows above are secondary.

### A.8 Split A single, retuned log-loss gain over Random (top rows, Holm p in brackets; none significant)

| Variant | old | retuned | AUC old | AUC retuned |
|---|---:|---:|---:|---:|
| Laplace BALD | -0.001 (1.000) | +0.037 (0.250) | +0.004 | +0.013 (0.099) |
| MaxHerding (pairs) | +0.032 | +0.034 (0.729) | +0.005 | +0.010 |
| BALD x P(decisive) | +0.004 | +0.030 (0.314) | +0.007 | +0.013 (0.059) |
| Core-set, relation-aware pairs | +0.041 | +0.029 (1.000) | -0.007 | +0.002 |
| Fisher D-optimal | +0.014 | +0.019 (1.000) | +0.006 | +0.011 (0.397) |
| ProbCover (pairs) | +0.004 | +0.018 (0.547) | -0.002 | +0.003 |
| Gap + posterior std (DeltaUCB-style) | -0.023 | +0.014 (1.000) | -0.012 | -0.001 |
| Deep-ensemble BALD x P(decisive) | +0.016 | +0.008 (1.000) | +0.010 | +0.011 (0.587) |
| Cluster-Margin | +0.021 | +0.008 (1.000) | -0.001 | -0.000 |

Source: `PD/JUDGMENT_UNIT_RETUNED_RESULTS.md` section 5 (full 32-variant tables for all four Split/mode combinations at lines 213-360).

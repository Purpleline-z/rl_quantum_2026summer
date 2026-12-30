# Part A: Data and the Main Relabeled v1.8 Study (technical digest)

Scope of this part: the data, the splits, the model, the endpoints, the acquisition strategies, the statistics, and every `relabeled_v18_*` study plus the old-label comparison. This file contains no paper prose. It is a digest of what the repository says and what the result files contain.

Conventions used throughout:

- REPO = `/home/user/rl_quantum_2026summer`. SC = `REPO/code/active_learning_studies/pair_disjoint_not_image_disjoint`. RES = `SC/results`. PAPER = `REPO/paper`. PIPE = `REPO/code/active_learning_program/pairwise_active_learning_pipeline.py`. Paths below are written relative to REPO unless stated.
- All "gain" numbers are differences in fractions (multiply by 100 for percentage points). "AUBC" in the scripts is NOT an area under a trapezoid. It is the difference of the ARITHMETIC MEAN of the six checkpoint values (budgets 10, 20, 30, 40, 50, 60) between a strategy and the mean of Random (see section 6).
- "p" is an unadjusted paired t-test p-value; "Holm" is the Holm-adjusted p-value over the family named in the row or table. CI is the 95% bootstrap CI of the mean paired difference.
- Standing project rules (stated in the task and the repo documents): only dataset `v1.8-relabeled` counts for headline results; Twinned(2x1) is excluded everywhere; the `Confidence` column is ignored (all weights 1); seeds 430-461 are RESERVED confirmation seeds; discovery seeds are 202, 303, 400-429.
- "UNCLEAR:" flags something I could not resolve from the repo. "OUT OF DATE" flags documents the repo itself or my checks show to be superseded.

---

## 1. Scientific goal and data

### 1.1 Goal

Sources: `README.md`, `paper/results_overview.md`, `paper/experiment_protocol.md` (English status table at the top), `paper/completion_report.md`.

The study asks whether active learning (choosing which pairwise human judgments of RHEED images to acquire) improves a Bradley-Terry (BT) reward model that is trained on frozen self-supervised (SimCLR ResNet-18) image features, relative to random acquisition, at small label budgets (10 to 60 acquired judgments beyond the initial ones). Two endpoints are used: (a) classification of held-out ideal reference images of surface reconstruction types, and (b) held-out pairwise preference prediction on decisive judgments (section 4). The headline protocol (`results/relabeled_v18_main`) uses the relabeled v1.8 labels only.

### 1.2 Images and groups

Source: `data/original data/`, verified by me with pandas and file counts.

| Item | Value | Source |
|---|---|---|
| Ideal folders (file counts) | STO_ideal_1x1 41, HTR 29, RT13 38, Twinned2x1 4, c6x2 42 | `data/original data/` folder listing |
| Unique SHA-256 identities per ideal folder | 1x1 41, HTR 26, RT13 36, Twinned 4, c6x2 41 | my SHA-256 check |
| Unique non-Twinned ideal identities | 144 (1x1 41, c6x2 41, RT13 36, HTR 26); no cross-class duplicates | my check |
| Trajectory images | 1124 images in dated subfolders under `data/original data/Trajectories/` | my count |
| Total files in `data/` | 1283 | my count |
| Pairwise relabeled CSV | 638 rows | see 1.3 |
| Pair groups (unordered image pairs) | 168 groups over 284 distinct images | my count of the relabeled CSV |
| Absolute scoring v1.8 file | 18 rows, all label "Bad" (labelers AJ 16, SY 2) | `data/original data/Quantum Label Data - Absolute_Scoringv1.8 (1).csv` |

Reconstruction types used (TYPE_ORDER in PIPE): `(1x1)`, `Twinned(2x1)`, `c(6x2)`, `(sqrt13 x sqrt13)` (called RT13), `HTR`. Twinned has a head index (index 1) but is silenced/excluded: all studies use four active types (heads 0, 2, 3, 4; `ACTIVE_HEADS=(0,2,3,4)` in `SC/new_pair_strategies.py`).

### 1.3 What a judgment, a group and a pair are

- A pairwise CSV row = one comparison of two images for one reconstruction type, with a Winner in {1, 2, tie, not_apply}. Here "1" means Image1 shows more of the type, "2" Image2, "tie" equal, "not_apply" the type does not apply. This row is the unit of acquisition ("judgment") in the main study (`SC/judgment_unit_study.py`; budgets count judgments).
- A "pair group" = the unordered image pair, `pair_id` = canonical sorted `" || "` join of the two image paths, containing all type rows of that pair. Initial data are drawn at the group level (10 groups), and the test set is drawn at the group level (34 groups).
- Budgets 10, 20, 30, 40, 50, 60 count acquired judgments (rows) added beyond the initial 10 groups' judgments (about 30 rows, per-seed mean 29.97).

Relabeled pairwise CSV composition (my pandas count of `data/original data/Quantum Label Data - Pairwise_Comparisonv1.8-relabeled.csv`):

| Subset | Rows |
|---|---|
| Total rows | 638 |
| Twinned(2x1) rows (dropped) | 108 |
| "Other" type rows (dropped by `canonical_type`, see caveat 9.8) | 9 |
| Four active-type rows (used) | 521 = 131 (1x1) + 113 (c6x2) + 148 (RT13) + 129 (HTR) |
| Pair groups in used data | 168 (rows per group: 1 row 22 groups, 2 rows 39, 3 rows 3, 4 rows 99, 5 rows 5; mean 3.10) |

Column names: Image1_Path, Image1_Name, Image2_Path, Image2_Name, Reconstruction_Type, Winner, Labeler_Name, Notes, Created_At, Brightness_1, Brightness_2, Confidence, Original_Winner, Original_Labeler, Label_Source.

The CSV `Created_At` range is 2025-12-06 to 2026-01-06 (this is the v1.8 time, not the relabel time). The `Confidence` column is blank in the relabeled CSV and is ignored (code `confidence_weight` maps "Confident" to 1.0, "Somewhat sure" to 0.7, everything else including blank to 1.0, `PIPE` line 244; with the relabeled CSV all weights are 1.0). In the old v1.8 CSV the Confidence column has 330 NaN / 293 Confident / 15 Somewhat sure (my count), but the old-label control study also uses weights from this mapping only if the Confidence column is present; UNCLEAR: whether `oldlabels_v18_main` read the original v1.8 CSV (with 0.7 weights on 15 "Somewhat sure" rows) or ignored Confidence. I checked `PIPE` line 244 (the mapping exists) and the old-label plan text, which says "The only difference to the main run is the 80 changed outcomes" (`paper/old_significant_strategies_plan.md`). The plan implies identical weights, but the code path was not traced to the end.

### 1.4 How labels were relabeled for v1.8-relabeled and what changed

Sources: `paper/data_notes.md`; `code/build_relabeled_pairwise_csv.py` (linking by timestamp-to-second, type and labeler; "Rules (decided by the project owner)" in its header); `data/original data/` CSVs; my counts.

- File lineage: `...Pairwise_Comparisonv1.8.csv` (638 rows, original v1.8 labels) and `...Pairwise_Comparisonv1.8-relabeled.csv` (638 rows). Label_Source counts in the relabeled CSV: `v1.8_unchanged` 525, `relabeled_2026-09` 80, `v1.8_unlinked_kept` 33. Original_Winner and Original_Labeler preserve the previous values. (The older `...Pairwise_Comparison.csv` has 234 rows and is not used.)
- 80 outcomes changed in total. 12 of them are Twinned rows (excluded), so 68 changed rows lie in the four active types. By type: 1x1 40, c6x2 17, HTR 9, RT13 2. (data_notes says "other 12 changed rows are Twinned"; verified: 12 Twinned, 0 Other.)
- Transitions among the 68 active changed rows (original -> relabeled): original 1 -> not_apply 7, -> tie 8; original 2 -> not_apply 8, -> tie 5; original not_apply -> 1: 2, -> 2: 7, -> tie 26; original tie -> 1: 1, -> 2: 2, -> not_apply 2.
- Outcome counts over the 521 active rows:

| Version | Winner=1 | Winner=2 | tie | not_apply | decisive (1+2) |
|---|---|---|---|---|---|
| Relabeled | 113 | 135 | 107 | 166 | 248 |
| Original v1.8 | 125 | 139 | 73 | 184 | 264 |

- Relabeled per-type outcomes (1 / 2 / tie / not_apply): 1x1 31/33/67/0; RT13 39/55/34/20; HTR 25/17/1/86; c6x2 18/30/5/60.
- Do not comment on labeler reliability. The relabeled CSV's Labeler_Name column includes `human_review` (56 rows) and `Jiangang` (34 rows) among others; this is recorded only as a fact about the file.
- History of the pairwise file: 40 trajectory rows were deleted from the v1.8 CSV (678 -> 638 rows) at commit `5ca1bb4`, because 8 trajectory images were byte-identical to ideal images (`code/ACADEMIC_REPORT_DRAFT.md` section 3.2). The older documents `code/TECHNICAL_REPORT.md` and `.../study_description.md` say "669 valid rows in 179 groups"; that is the older (OUT OF DATE) working-slides number, not the current 638/168/284.

### 1.5 Outcome types

The model is trained with four outcome types per row (`frozen_encoder_reward_head.fit_head`, section 3): winner 1, winner 2, tie, not_apply. For the preference endpoint only decisive rows (1 or 2) are scored (section 4).

### 1.6 Ideal reference images

Source: `PIPE` `_split_ideals`; data-freeze manifests in `RES/relabeled_v18/data_freeze/`.

- Ideal images are expert-selected example images of each reconstruction type, stored in class folders. They carry the class label directly and are used in two ways: (1) as the evaluation set for the ideal-image classification endpoint (56 test images), and (2) as anchors for training (88 reference images, which define the reference-anchor loss and the comparison images for win rates).
- Split per seed: per class, remove SHA-256 duplicates, shuffle with `Random(seed)`, `ntest = round(n*0.4)`, utility fraction 0 (env `RHEED_IDEAL_UTILITY_FRACTION=0`), the rest are references. Per-seed counts (verified by arithmetic and by `ideal_total=56` in the cells): test 16 / 16 / 14 / 10 (1x1 / c6x2 / RT13 / HTR) = 56; references 25 / 25 / 22 / 16 = 88; total 144.

### 1.7 Trajectory and bad images

- "Bad" anchors: the 18 images with absolute score "Bad" in `Absolute_Scoringv1.8 (1).csv` are used as bad reference images in a hinge loss (section 3). `bad_reference_count` = 18 in every freeze manifest (`RES/relabeled_v18/data_freeze/`).
- Trajectory images (1124 files) are used in the repo for other studies (graph methods, trajectory analyses described in `code/ACADEMIC_REPORT_DRAFT.md`); I did not find them used by the main relabeled study training or evaluation. UNCLEAR: whether any later study in the repo outside this part uses trajectory images as an unlabeled pool in the relabeled protocol. I checked `relabeled_main_study.py`, the pipeline loader and the freeze audit, none of which load Trajectories for training.
- `data/temporal_constraints.json` is tentative (all rules `enabled:false`). `data/metadata/process_metadata_template.csv` contains only a header.

---

## 2. Splits and seeds

Sources: `SC/pair_preference_endpoint.py` (`split_classifier2_style`, `split_heldout`), `SC/run_pair_endpoint_study.py`, `SC/relabeled_main_study.py`, freeze logs in `RES/relabeled_v18/data_freeze/`.

### 2.1 Split B ("classifier2-style", the main study)

Environment defaults in `relabeled_main_study.py`: `JU_SPLIT=B`, `JU_OUT=B_groups`, `JU_MODE=sequential`, `RHEED_DATASET_VERSION=v1.8-relabeled`, `RHEED_IDEAL_TEST_FRACTION=0.4`, `RHEED_IDEAL_UTILITY_FRACTION=0`.

Per seed, `split_classifier2_style`:

1. Shuffle all 168 pair groups with `Random(seed*1000 + 29)`.
2. Test = the first `round(0.2 * 168) = 34` groups.
3. Drop (from the pool) every group that shares an image with the test groups ("pair-disjoint, not image-disjoint" refers to the other direction: pool/initial groups can share images among themselves).
4. Initial set (10 groups): greedy type coverage (choose groups to cover the four types), then fill to 10 groups.
5. Remaining groups are the candidate pool.
6. No validation images or validation pairs (see section 9: deviation of protocol noted in `paper/experiment_protocol.md`).

Measured per-seed statistics (my computation from cell manifests):

| Study | Seeds | Pool judgments mean (range) | Initial judgments mean (range) | Test decisive rows mean (range) | Pool groups mean (range) |
|---|---|---|---|---|---|
| main (discovery) | 32 | 329.22 (306-350) | 29.97 (21-38) | 50.34 (38-66) | 106.19 (99-113) |
| confirm | 32 | 332.00 (309-353) | 30.31 (24-36) | 49.72 (38-58) | 106.44 (101-112) |
| imagenet | 16 | 334.50 | - | 50.38 (38-62) | - |
| oldlabels (same splits, old labels) | 32 | - | - | 53.34 (42-67) | - |
| batch5 | 12 | - | - | 48.58 (38-60) | - |
| Split A | 16 | 223.56 (208-250) | 30.81 (25-35) | 58.56 (47-76) | 71.94 (68-77) |

Test groups: 34 (Split B), 40 (Split A). `paper/results_overview.md` states "preference test sets are 34 groups with 38-60 decisive judgments per seed". My computed discovery range is 38-66 (mean 50.34); confirm 38-58. The documented upper bound 60 disagrees with my computed maximum 66 for the main discovery seeds (sources: cell manifests under `RES/relabeled_v18_main/B_groups/sequential/`).

Note that under old labels the test decisive-row count differs (53.34 vs 50.34), because decisive-ness of the held-out rows also depends on the label version.

### 2.2 Split A (secondary, `relabeled_v18_splitA`)

`split_heldout`, salt 17: 10 initial groups, 20 validation groups, 40 test groups, pool about 72 groups (see table). The validation groups are not used for tuning (so calibrated log-loss could be computed but the study's primary results do not use it; in Split B calibrated log-loss is NaN, because there is no validation set). Output directory `A_groups`.

### 2.3 Ideal-image split

See 1.6: 88 references / 56 test / 0 validation per seed (the earlier draft in `code/ACADEMIC_REPORT_DRAFT.md` used 28 test / 28 utility-validation / 88 reference; the relabeled study merges to 56 test and 0 validation, consistent: 28+28 = 56).

### 2.4 Seed lists

| Role | Seeds | Source |
|---|---|---|
| Development (recipe tuning, convergence) | 42, 79, 123 | `RES/relabeled_v18/schedule.json`, `RES/relabeled_v18_convergence` |
| Discovery (main study) | 202, 303, 400-429 (32 seeds) | `paper/results_overview.md` |
| Reserved/confirmation | 430-461 (32 seeds) | `paper/relabeled_v18_confirmation_preregistration.md` |
| 16-seed secondary studies (anchor4, imagenet, splitA, oldsig, anchor ablation) | 202, 303, 400-413 | `paper/completion_report.md`, cell file lists |
| oldsig confirm | 414-429 | `paper/old_significant_strategies_plan.md` |
| batch5 | 202, 303, 400-407, 410, 411 (12 seeds; 408 and 409 absent) | cell file list (see caveat 9.4) |
| Pooled | 64 = 202, 303, 400-461 | `pool_oldsig.py`/analysis |

Data freeze: `RES/relabeled_v18/data_freeze/` has 67 manifests and logs (seeds 42, 79, 123, 202, 303, 400-461), `exit_codes.txt` with 67 lines all `0`. Seed 202 log: "Excluding 108 Twinned(2 x 1) pairwise rows", "Validated 521 rows / 168 pairs. Pretrain=10, candidate=158, pairwise image overlap=7". Partitions per seed: initial 10, pool 158, reference 88, utility 0, test 56 (the 10 + 158 = 168 are pair counts; "pool 158" in the manifest counts the candidate pairs before removing groups that overlap with the test split; the per-seed pool of 99-113 groups after test removal is what acquisition uses). UNCLEAR: the precise meaning of "candidate=158" (it is 168 minus initial 10 groups) versus the test-removed pool (99-113 groups). I checked the log lines and the manifests, and the per-seed pool counts are the cell-manifest numbers in the table above.

### 2.5 Leakage handling

- Content identity: SHA-256 of image bytes; `exclude_all_ideal_identities_from_pairwise=True` (in `SC/run_frozen_encoder_task3.py make_experiment`) removes any pairwise row whose image is byte-identical to any ideal image (reference or test).
- Audit per seed (freeze manifests): all overlap fields 0 (initial/pool/test/reference leakage), `bad_reference_count` 18, `excluded_all_ideal_identity_pairwise_rows` 0 (so no row had to be removed, consistent with the 40-row trajectory cleanup having been done earlier). A counter named `excluded_test_identity_pairwise_rows` has value 521 in the manifest I read; this is an oddly named counter and appears to count rows examined; UNCLEAR: its intended meaning (I did not find a doc explaining it).
- The held-out preference test set shares no image with the pool (step 3, section 2.1).
- Settings file: `RES/relabeled_v18/data_freeze/data_freeze_settings.json`.

---

## 3. Model

Sources: `PIPE`; `SC/frozen_encoder_reward_head.py` (`fit_head`, ideal evaluation); `SC/run_frozen_encoder_task3.py`; `RES/relabeled_v18/schedule.json`; convergence results in `RES/relabeled_v18_convergence`.

### 3.1 Architecture

- Encoder: SimCLR-pretrained ResNet-18, FROZEN, 512-d features cached once (`FEATURE_CACHE`); preprocessing: Resize to 224, grayscale replicated to 3 channels, Normalize mean 0.5 / std 0.25 (`PIPE`). Only the head is trained. (Alternative encoder in `relabeled_v18_imagenet`: ImageNet ResNet-18 features.)
- Reward head (`BTModel.reward_head`): `Linear(512, 256) -> ReLU -> Dropout(0.2) -> Linear(256, 5)`; one output per type in TYPE_ORDER; the Twinned output exists but is silenced (not used in training or evaluation). During head fitting `head.eval()` is set (dropout inactive).
- Per-type reward: the score of an image for type t is output t. For a judged row of type t, the BT logit is `a - b = score_t(img1) - score_t(img2)`.

### 3.2 Loss (per fit)

For each judgment row with weight w (all 1 in this study):

| Winner | Per-row term |
|---|---|
| 1 | `-log sigmoid(a - b)` |
| 2 | `-log sigmoid(b - a)` |
| tie | `abs(a - b)` |
| not_apply | `relu(a) + relu(b)` |

The per-row terms are weighted by `confidence_weight`, summed, and divided by the number of rows. Additional terms:

- Reference-anchor loss, weight 0.25: mean over ordered class pairs of `-log sigmoid(s_pref[:,col] - s_other[:,col]).mean()` (ideal reference images of the preferred class should score higher than reference images of other classes on that class's head).
- Bad-image loss, weight 0.10: `relu(head(bad) + 1.0).mean()` over the 18 bad images.
- If there are no rows, only the anchor and bad terms are used (this is the `anchors_only` condition).

### 3.3 Training schedule (frozen recipe)

AdamW, learning rate 3e-3, weight decay 1e-4, full batch, 3000 steps, gradient clipping 1.0, fresh head initialized from the seed at every fit (no warm start). Ensemble heads (used by ensemble-based strategies): `head_seed = 1000 + k`, k < 8 (`ENSEMBLE_SIZE = 8` in `judgment_unit_study.py`). Sources: `SC/frozen_encoder_reward_head.py`, `RES/relabeled_v18/schedule.json`.

Recipe selection (`RES/relabeled_v18/schedule.json`): learning_rate 0.003, steps 3000, chosen by a convergence rule on dev seeds 42/79/123; "observed 0.7%, -0.3%, 1.8%, 0.6% at 3000 steps" (relative loss drop over the final steps for 10/20/50/110 groups; I verified the csvs: 0.0070 / -0.0026 / 0.0184 / 0.0064). Held-out preference log-loss worsens with more steps (e.g. at 10 groups the held-out preference log-loss mean is 0.363 at 100 steps and 0.613 at 3000 steps; source `RES/relabeled_v18_convergence/*.csv`). The recipe was frozen at commit `c4f4d08b8` (2026-12-21 04:27:51 UTC), before the first main result commit `6cfffc69c` (04:32:46).

ImageNet-feature variant: the same lr/3000-step recipe was re-checked in `RES/imagenet_convergence`.

### 3.4 Anchor weight

Anchor weight 0.25 is the default (`RELABELED_ANCHOR_WEIGHT` env switch). `relabeled_v18_anchor4` uses weight 4 in every fit (section 7.7); the ablation in section 7.8 varies it over 0, 0.25, 1, 4, 16.

---

## 4. Evaluation endpoints

Sources: `SC/frozen_encoder_reward_head.py`, `SC/pair_preference_endpoint.py` (`evaluate_full`).

1. Ideal-image classification accuracy (primary endpoint 1, "ideal accuracy"). For a test ideal image x and candidate class c: win rate = mean over all reference images z of OTHER classes of `sigmoid(score_c(x) - score_c(z))`. Predict the class with the largest win rate (argmax). Accuracy is the fraction correct over the 56 test images (16/16/14/10 per class). Evaluated at the initial-only model (budget 0) and at each checkpoint 10..60.
2. Held-out preference metrics on the decisive rows of the 34 held-out test groups (Split B): AUC of `score_t(img1) - score_t(img2)` predicting Winner=1 (the primary preference endpoint, "preference AUC"), decisive accuracy, and BT log-loss (secondary). Calibrated log-loss requires a validation set; it is NaN in Split B. Test decisive rows per seed: mean 50.34 (38-66).
3. "Labels saved" (secondary): at each seed, the number of acquired labels Random would need to reach the strategy's value at budget 60, computed on the mean Random curve over the grid; a guard sets the value to the grid maximum when Random never reaches the level (so "0.833" for Fisher on AUC in the main study is the grid-max ratio). Not defined for accuracy (NaN) in `aubc_and_labels_saved.csv`. Source: `SC/analyze_relabeled.py`, `RES/relabeled_v18_main/analysis/aubc_and_labels_saved.csv`.

Reference conditions (computed per seed by `RELABELED_CONDITIONS=1`):

| Condition | Meaning |
|---|---|
| anchors_only | No pairwise judgments: head trained on reference anchors and bad images only |
| initial_only | Initial 10 groups' judgments only (budget 0) |
| full_pool | Initial plus the entire pool's judgments (all labels acquired) |
| full_pool_shuffled | Full pool with winners shuffled within type (rng seed = seed*17 + 5), a negative control |

Main study values (mean +/- 95% CI half-width, 32 seeds; `RES/relabeled_v18_main/analysis/summary.md`):

| Condition | Ideal acc | Pref AUC | Dec. acc | Pref log-loss |
|---|---|---|---|---|
| anchors_only | 0.891 +/- 0.014 | 0.891 +/- 0.019 | 0.821 +/- 0.022 | 1.018 +/- 0.179 |
| initial_only | 0.857 +/- 0.016 | 0.893 +/- 0.016 | 0.811 +/- 0.021 | 0.813 +/- 0.153 |
| full_pool | 0.863 +/- 0.017 | 0.918 +/- 0.015 | 0.854 +/- 0.019 | 0.825 +/- 0.228 |
| full_pool_shuffled | 0.760 +/- 0.022 | 0.596 +/- 0.038 | 0.566 +/- 0.031 | 1.232 +/- 0.145 |

### 4.1 Baselines for the ideal endpoint

Source: `code/active_learning_studies/classification_baselines/results/relabeled_v18_frozen/metrics.csv` and `.../relabeled_v18_finetune_all/metrics.csv` (32 seeds); verified by me; they match `paper/results_overview.md`.

| Baseline (accuracy, 32-seed mean) | Value |
|---|---|
| ImageNet ResNet-18 + logreg | 0.9470 (1-NN 0.9353, 5-NN 0.9157, prototype 0.7578) |
| ImageNet ResNet-50 + logreg | 0.9297 |
| ImageNet ViT-B/16 + logreg | 0.9408 |
| Raw pixels (64) + logreg | 0.9118 |
| SimCLR + logreg | 0.8906 (1-NN 0.8795, 5-NN 0.8834, prototype 0.5407) |
| Random-init ResNet-18 + logreg | about 0.90 (approximate; read from the file) |
| Peak profile (24) + logreg | 0.8890 |
| Fine-tune ImageNet ResNet-18 | 0.9397 (sd 0.0239) |
| Fine-tune ImageNet ViT | 0.9408 (sd 0.0285) |
| Fine-tune random-init ResNet-18 | 0.8610 (sd 0.0902) |
| Fine-tune SimCLR ResNet-18 | 0.8047 (sd 0.1941) |

Reward model vs baselines, paired difference in percentage points +/- CI (`RES/relabeled_v18_main/analysis/reward_model_vs_baselines.csv`):

| Reward-model condition (acc) | vs imagenet_resnet18+logreg (0.947) | vs imagenet_vit_b_16+logreg (0.941) | vs raw_pixels_64+logreg (0.912) | vs simclr+logreg (0.891) |
|---|---|---|---|---|
| anchors_only (0.891) | -5.6 +/- 1.2 | -5.0 +/- 1.6 | -2.1 +/- 1.5 | +0.0 +/- 1.1 |
| initial_only (0.857) | -9.0 +/- 1.9 | - | - | - |
| random@60 (0.857) | -9.0 +/- 1.8 | - | - | - |
| fisher_dopt@60 (0.867) | -8.0 +/- 1.6 | -7.4 +/- 1.8 | -4.5 +/- 1.5 | -2.3 +/- 1.7 |

(Dashes mean the row was not listed by me from the file.)

---

## 5. Acquisition strategies

Sources: `SC/judgment_unit_strategies.py` (selectors, `make_selector`, `STRATEGY_FAMILY` with 33 variants), `SC/new_pair_strategies.py`, `SC/pair_acquisition_methods.py`, `SC/pair_acquisition_shared_calculations.py`, `SC/relabeled_main_study.py`.

### 5.1 Setting

- Each strategy chooses acquired judgments (rows) from the pool. After acquisition the head is refit from scratch on initial + acquired rows (section 3).
- Sequential mode (main study): rounds of 10 judgments; the model is retrained between rounds; checkpoints at 10, 20, 30, 40, 50, 60. Single-shot mode: all K are chosen once from the initial-only model, then the model is trained on the union (checkpoint per K). `batch5` uses rounds of 5.
- Main set (`MAIN` in `relabeled_main_study.py`): `uncertainty`, `core_set`, `cluster_margin_pairwise`, `fisher_dopt`, plus Random replicates r0, r1 by default (`RELABELED_EXTRA_RANDOM=1` adds r2-r4; the current on-disk main analysis uses 5 replicates).
- Switches: `RELABELED_STRATEGIES`, `RELABELED_ANCHOR_WEIGHT`, `RELABELED_ROUND`, `RELABELED_CONDITIONS`.

### 5.2 The five main strategies

| Strategy | Level | Definition | Needs |
|---|---|---|---|
| Random (replicates r0..r4) | row | Uniform random draw of judgments from the pool without replacement, seeds from `random_picks` | nothing |
| Uncertainty | row | Own-head Bernoulli entropy of `sigmoid(a-b)` for the row's own type head; pick the highest entropy rows | current model |
| Core-set | pair | Farthest-first (k-center greedy) on the mean pair embedding (mean of the two image embeddings); each picked pair reveals one random type row | embeddings (current model not required for choice) |
| Cluster-Margin (`cluster_margin_pairwise`) | row | Margin pre-filter: keep the min(10*budget, |C|) rows with smallest margin, then round-robin across 20 KMeans clusters of pair embeddings | current model, embeddings |
| Fisher D-optimal (`fisher_dopt`) | row | Greedy maximization of `log(1 + w * phi^T M^{-1} phi)` where phi is the last-layer hidden-feature difference (img1 minus img2) for the row's own head, ridge 1, `w = p(1-p)`; M is updated rank-one after each selection | current model, hidden features |

Common config (`SC/run_frozen_encoder_task3.py make_experiment`): `initial_pairs=10`, `candidate_pairs=158`, `dropout_p=0.2`, `mc_samples=10`, `clusters=20`, `diversity_lambda=0.5`, encoder SimCLR.

Note on core-set: in the single-shot/budget accounting it acts at the pair level and the realized acquired rows are counted as judgments (budget 60 means 60 rows from 60 distinct pairs; see composition table below).

### 5.3 Old-significant rules (secondary studies `relabeled_v18_oldsig`, `_oldsig_confirm`)

Eight additional rules (plan in `paper/old_significant_strategies_plan.md`, with addendum): `ensemble_bald`, `ensemble_bald_decisive`, `laplace_bald`, `cluster_quota_uncertainty_lf`, `fass_pairs`, `badge_pairs`, `image_coverage_uncertainty`, `dpp_pairs`. Ensemble rules use 8 heads (`head_seed = 1000+k`). Definitions are in `SC/judgment_unit_strategies.py` (UNCLEAR: I did not transcribe each of the eight definitions in detail beyond names; consult that file and the plan for formulas).

### 5.4 Composition of the acquired judgments

Source: `RES/relabeled_v18_main/analysis/selected_judgments_composition.csv`, budget 60 (means over 32 seeds):

| Selection | decisive share | tie share | not_apply share | distinct pairs |
|---|---|---|---|---|
| POOL (all pool rows) | 0.482 | 0.202 | 0.316 | 106.188 |
| Random | 0.478 | 0.207 | 0.315 | 48.031 |
| core_set | 0.484 | 0.255 | 0.261 | 60.0 |
| fisher_dopt | 0.318 | 0.193 | 0.489 | 41.594 |
| uncertainty | 0.244 | 0.385 | 0.370 | 43.281 |
| cluster_margin | 0.301 | 0.329 | 0.370 | 41.156 |

Documented consequence (overview): Fisher, Uncertainty and Cluster-Margin choose fewer decisive rows than Random (decisive share 0.318 / 0.244 / 0.301 vs 0.478).

---

## 6. Statistics

Sources: `SC/analyze_relabeled.py`, `SC/pool_oldsig.py`, `SC/compare_label_versions.py`, `paper/relabeled_v18_confirmation_preregistration.md`.

- Design: all comparisons are paired by seed (same split, same initial set, same test set for every strategy).
- Per-budget test: for each strategy x budget (4 strategies x 6 budgets = 24 tests per metric) the per-seed difference (strategy minus Random mean) is tested with `scipy.stats.ttest_1samp(diff, 0)`; Holm correction over the 24 tests per metric.
- AUBC (arithmetic-mean area): per seed, (mean over the 6 budgets of the strategy's metric) minus (mean over the 6 budgets of the Random mean). Paired t-test over seeds; Holm over the 4 strategies per metric. 95% CI by bootstrap of seeds: 4000 resamples, rng seed 12345.
- Random baseline: mean of the Random replicates present for all complete seeds (2 or 5; see section 7.1.1).
- "Labels saved": section 4.
- `compare_label_versions.py`: gain over the mean of Random r0 and r1, old minus new, paired t-test, Holm over 4 strategies.
- `pool_oldsig.py`: pools `relabeled_v18_oldsig` (202, 303, 400-413) and `relabeled_v18_oldsig_confirm` (414-429) into 32 seeds; Holm over 3 rules (cluster_quota_uncertainty_lf, dpp_pairs, ensemble_bald).
- Oldsig main analysis: Holm over 8 rules.
- Preregistration (`paper/relabeled_v18_confirmation_preregistration.md`, committed `2ecc80054` at 06:17:35 on 2026-12-21, before the confirmation cells `3422d08d7` at 08:47:27): confirmation criterion = Holm-adjusted p < 0.05 on preference-AUC AUBC (4 strategies, paired t, 32 reserved seeds 430-461). It states a one-sided direction but tests two-sided; per-budget Holm is secondary; the pooled table is exploratory.
- Multiplicity: no correction across the different studies or the two endpoints (each metric is its own family).

---

## 7. Results of every relabeled_v18_* study

All numbers below were copied from `RES/<study>/analysis/summary.md`, `aubc_and_labels_saved.csv`, `paired_vs_random.csv` unless another path is given. For `main`, `confirm`, `pooled`, the files on disk are the 5-replicate regenerations; the preregistered 2-replicate numbers come from the previous git versions (read-only `git show 9288b2f4b~1` for main, `3422d08d7` for confirm/pooled) and from the prose in `paper/results_overview.md`.

### 7.1 Main study `relabeled_v18_main`

- Purpose: headline comparison of the four strategies vs Random, sequential rounds of 10, budgets 10-60, Split B, relabeled labels, 32 discovery seeds (202, 303, 400-429).
- Differences from the base config: none (it is the base). Cells: `RES/relabeled_v18_main/B_groups/sequential` 288 files (32 seeds x 9: random r0-r4 plus 4 strategies); single `B_groups/single` 32 (initial_only); conditions 128 (4 x 32).
- Commit history: recipe `c4f4d08b8`; first main results `6cfffc69c`; extra Random replicates r2-r4 `ec164249d` (2026-12-22 02:43); 5-replicate regenerated analysis `9288b2f4b` (04:23).

#### 7.1.1 AUBC vs Random (accuracy, preference AUC)

Current (5-replicate Random):

| Strategy | Ideal-acc AUBC gain (p, Holm) | Pref-AUC AUBC gain [95% CI] | p | Holm |
|---|---|---|---|---|
| Uncertainty | -0.00076 (0.8665, 1.0) | +0.00155 [-0.00706, 0.00932] | 0.72255 | 0.72255 |
| Core-set | +0.00379 (0.308, 1.0) | +0.00824 [0.00019, 0.01614] | 0.05179 | 0.15538 |
| Cluster-Margin | +0.00035 (0.934, 1.0) | +0.00847 [0.00012, 0.01597] | 0.05198 | 0.15538 |
| Fisher D-opt | -0.00104 (0.812, 1.0) | +0.00968 [0.00374, 0.01568] | 0.00365 | 0.01461 |

Preregistered baseline (2-replicate Random):

| Strategy | Pref-AUC AUBC gain [95% CI] | p | Holm | Ideal-acc AUBC gain (Holm) |
|---|---|---|---|---|
| Uncertainty | +0.00349 | - | 0.51027 | +0.00079 (>= 0.836) |
| Core-set | +0.01018 [0.0013, 0.01884] | 0.03196 | 0.09588 | +0.00535 (0.836) |
| Cluster-Margin | +0.01041 [0.0002, 0.02015] | - | 0.10638 | +0.00191 (>= 0.836) |
| Fisher D-opt | +0.01162 [0.00519, 0.01826] | 0.00151 | 0.00603 | +0.00051 (>= 0.836) |

Dashes mean the value was not recorded in my notes (UNCLEAR for that cell; check `git show 9288b2f4b~1:code/active_learning_studies/pair_disjoint_not_image_disjoint/results/relabeled_v18_main/analysis/summary.md`).

Random replicate sanity: differences between Random r1 and r0 are within noise (`paired_vs_random.csv`).

#### 7.1.2 Per-budget means (5-replicate, 32 seeds)

Ideal-image accuracy:

| Method | 10 | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|---|
| Random | 0.861 | 0.863 | 0.867 | 0.865 | 0.861 | 0.860 |
| Uncertainty | 0.847 | 0.865 | 0.859 | 0.864 | 0.866 | 0.872 |
| Core-set | 0.865 | 0.869 | 0.868 | 0.866 | 0.866 | 0.867 |
| Cluster-Margin | 0.860 | 0.864 | 0.862 | 0.863 | 0.863 | 0.867 |
| Fisher | 0.867 | 0.858 | 0.861 | 0.858 | 0.859 | 0.867 |

Initial-only: 0.857.

Preference AUC:

| Method | 10 | 20 | 30 | 40 | 50 | 60 |
|---|---|---|---|---|---|---|
| Random | 0.899 | 0.903 | 0.904 | 0.906 | 0.908 | 0.909 |
| Uncertainty | 0.891 | 0.903 | 0.901 | 0.912 | 0.916 | 0.917 |
| Core-set | 0.903 | 0.909 | 0.918 | 0.918 | 0.916 | 0.916 |
| Cluster-Margin | 0.901 | 0.907 | 0.915 | 0.916 | 0.919 | 0.923 |
| Fisher | 0.911 | 0.913 | 0.918 | 0.917 | 0.918 | 0.913 |

Initial-only: 0.893.

Labels saved: Fisher on AUC `saved_vs_random_at_60` = 0.833 (this is the grid maximum; CI 0.530-0.833); not defined for accuracy.

Reference conditions: see section 4 table.

Overview-level statement for the main study (from `paper/results_overview.md`): no strategy beats Random on ideal accuracy; on preference AUC the gains are small and the preregistered confirmation criterion was not met (see 7.2).

### 7.2 Confirmation `relabeled_v18_confirm`

- Purpose: preregistered confirmation on the reserved seeds 430-461 (32 seeds), same config as main. Preregistration: `paper/relabeled_v18_confirmation_preregistration.md`. Cells: `RES/relabeled_v18_confirm` 288 sequential + 32 single.
- Criterion: Holm p < 0.05 on preference-AUC AUBC over the 4 strategies, paired t-test, 32 seeds.

2-replicate (preregistered) analysis:

| Strategy | Pref-AUC AUBC gain [95% CI] | p | Holm | Ideal-acc AUBC gain |
|---|---|---|---|---|
| Uncertainty | +0.00956 | - | 0.08202 | +0.00079 |
| Core-set | -0.01393 [-0.02538, -0.00273] | - | 0.07116 | -0.00423 |
| Cluster-Margin | +0.01247 [0.00122, 0.0238] | 0.04101 | 0.08202 | -0.00312 |
| Fisher D-opt | +0.01335 [0.00217, 0.0231] | 0.01779 | 0.07116 | +0.00498 (p 0.24116) |

All accuracy Holm = 0.96465. Result: the preregistered criterion was NOT MET.

5-replicate (sensitivity, current files):

| Strategy | Pref-AUC gain [95% CI] | p | Holm | Ideal-acc gain |
|---|---|---|---|---|
| Uncertainty | +0.00832 | 0.04117 | 0.04347 | +0.00296 |
| Core-set | -0.01517 [-0.02484, -0.00543] | 0.00515 | 0.02062 | -0.00206 |
| Cluster-Margin | +0.01123 [0.00257, 0.02065] | 0.02174 | 0.04347 | -0.00095 |
| Fisher D-opt | +0.01211 [0.00356, 0.01953] | 0.00603 | 0.02062 | +0.00714 [0.00119, 0.01289] (p 0.02538, Holm 0.10152) |

Note the 2-replicate and 5-replicate analyses give different significance verdicts on the AUC family (Holm 0.07-0.08 vs 0.02-0.04). The 5-replicate rerun was a post hoc sensitivity analysis, added after the preregistered result (commits a43777c56 at 04:56 on 2026-12-22 for the extra confirm replicates; 697b27f20 at 07:25 for the 5-replicate confirm/pooled analysis).

### 7.3 Pooled `relabeled_v18_pooled`

- Purpose: exploratory pooling of the main and confirmation seeds (64 seeds, 202, 303, 400-461). The pooling was decided after seeing both sets (exploratory). Cells: 576 sequential + 64 single.

Pref-AUC AUBC gain:

| Strategy | 2-replicate: gain (p, Holm) | 5-replicate: gain [CI] (p, Holm) |
|---|---|---|
| Uncertainty | +0.00652 (Holm 0.15264) | +0.00493 (Holm 0.19183) |
| Core-set | -0.00187 (Holm 0.63623) | -0.00347 (Holm 0.33096) |
| Cluster-Margin | +0.01144 (p 0.00445, Holm 0.01334) | +0.00985 [0.00376, 0.01578] (Holm 0.00709) |
| Fisher D-opt | +0.01249 [0.00617, 0.01837] (p 0.00017, Holm 0.00068) | +0.01090 [0.0058, 0.01559] (p 0.00007, Holm 0.00027) |

Accuracy (5-replicate): all Holm 1.0 (Fisher +0.00305).

### 7.4 Single-shot `relabeled_v18_single`

- Purpose: acquisition chosen once from the initial-only model (no retraining between rounds). 32 seeds; Random = r0, r1 only. Cells: `RES/relabeled_v18_single/B_groups/single` 224 (32 x 7), sequential 0. Run after the sequential main (deviation in `paper/experiment_protocol.md`; commit `702ea3d20`, 2026-12-21 12:07).

| Strategy | Pref-AUC AUBC gain [CI] (Holm) | Ideal-acc AUBC gain (Holm) |
|---|---|---|
| Uncertainty | -0.0083 (0.174) | Holm 1.0 |
| Core-set | -0.00842 (0.3006) | Holm 1.0 |
| Cluster-Margin | -0.00314 (0.76226) | Holm 1.0 |
| Fisher D-opt | +0.00281 [-0.00342, 0.00847] (0.76226) | +0.00572 (Holm 0.46165) |

### 7.5 Batch size 5 `relabeled_v18_batch5`

- Purpose: sequential rounds of 5 judgments (`RELABELED_ROUND=5`). 12 seeds: 202, 303, 400-407, 410, 411 (see caveat 9.4). Cells: 72 sequential (12 x 6: r0, r1, 4 strategies).

| Strategy | Pref-AUC AUBC gain (Holm) | Ideal-acc AUBC gain [CI] (p, Holm) |
|---|---|---|
| Uncertainty | -0.00062 | +0.00955 [0.00434, 0.01438] (p 0.00551, Holm 0.02205) |
| Core-set | -0.00013 | +0.01004 (Holm 0.22954) |
| Cluster-Margin | +0.00651 (Holm 0.92173) | +0.01327 [0.00422, 0.0222] (p 0.01846, Holm 0.05539) |
| Fisher D-opt | +0.00432 [-0.00398, 0.01461] (Holm 1.0) | +0.00335 (Holm 0.73964) |

Random r1 - r0 shows large differences at 10 judgments (accuracy +0.0208, p 0.0187) and at 40 (-0.0253). The overview says the accuracy hit is treated as chance unless replicated. The summary header prints "rounds of 10" (hard-coded) although rounds are 5.

### 7.6 ImageNet features `relabeled_v18_imagenet`

- Purpose: the same protocol with ImageNet ResNet-18 features (`FEATURE_CACHE` alternative). 16 seeds (202, 303, 400-413). Cells: 96 sequential + 16 single + 64 conditions. Recipe lr 3e-3 / 3000 steps re-checked in `RES/imagenet_convergence`.

Reference conditions (acc / AUC): anchors_only 0.942 +/- 0.015 / 0.871 +/- 0.024; initial_only 0.935 / 0.896; full_pool 0.924 / 0.931; full_pool_shuffled 0.812 / 0.607.

AUBC gain:

| Strategy | Pref-AUC gain (Holm) | Ideal-acc gain (Holm) |
|---|---|---|
| Fisher D-opt | +0.01631 [0.00687, 0.0259] (p 0.00517, Holm 0.02066) | Holm >= 0.362 |
| Uncertainty | +0.00877 (Holm 0.22668) | Holm >= 0.362 |
| Core-set | -0.0027 | +0.00949 (Holm 0.26616) |
| Cluster-Margin | -0.00209 | Holm >= 0.362 |

### 7.7 Anchor weight 4 `relabeled_v18_anchor4`

- Purpose: anchor loss weight 4 in every fit. 16 seeds. Cells: 96 sequential + 16 single. UNCLEAR: step count (I did not re-check whether it stayed at 3000).

| Strategy | Pref-AUC AUBC gain (Holm) | Ideal-acc gain (Holm) |
|---|---|---|
| Cluster-Margin | +0.01343 [0.00729, 0.0196] (p 0.00093, Holm 0.00373) | -0.00632 (Holm 0.25196) |
| Fisher D-opt | +0.00954 (Holm 0.31176) | Holm >= 0.25196 |
| Uncertainty | +0.00551 (Holm 0.31176) | Holm >= 0.25196 |
| Core-set | +0.00213 (Holm 0.78117) | Holm >= 0.25196 |

### 7.8 Anchor-weight ablation `relabeled_v18_anchor_ablation`

- Purpose: effect of the anchor weight on the reference conditions. 16 seeds, weights 0, 0.25, 1, 4, 16; 224 cells; script `SC/anchor_weight_ablation.py`. Values from `RES/relabeled_v18_anchor_ablation/cells/` (my verification; match overview item 9).

| Condition | w=0 | 0.25 | 1 | 4 | 16 |
|---|---|---|---|---|---|
| anchors_only, ideal acc | - | 0.8806 | 0.8817 | 0.8817 | 0.8817 |
| full_pool, ideal acc | 0.4688 (sd 0.1553) | 0.8516 | 0.8616 | 0.8728 | 0.8895 |
| initial_only, ideal acc | 0.4196 | 0.8482 | 0.8694 | 0.8683 | 0.8694 |
| full_pool, pref AUC | 0.9235 | 0.9208 | 0.9233 | 0.9255 | 0.9244 |
| initial_only, pref AUC | 0.8148 | 0.9051 | - | - | - |

(For the anchors_only row, the figures follow the weights .25/1/4/16 as I listed them.)

### 7.9 Split A `relabeled_v18_splitA`

- Purpose: alternate split with 10 initial / 20 validation / 40 test groups (validation not used for tuning). 16 seeds. Cells `A_groups` 96 + 16.

| Strategy | Ideal-acc gain (Holm) | Pref-AUC gain (Holm) |
|---|---|---|
| Fisher D-opt | +0.00939 [0.00046, 0.01916] (p 0.08156, Holm 0.32624) | +0.00775 (Holm 0.50413) |
| Uncertainty | +0.00177 (Holm 1.0) | -0.00017 |
| Core-set | -0.00177 (Holm 1.0) | -0.0105 (Holm 0.52408) |
| Cluster-Margin | -0.0027 (Holm 1.0) | -0.0024 |

### 7.10 Old labels control `oldlabels_v18_main`

- Purpose: the same protocol on the ORIGINAL v1.8 labels (same 32 seeds, same splits, same recipe, Random r0 and r1). Plan commit `310d7ae0e` (2026-12-21 17:43), results `8701a0031` (17:45). Cells: 192 sequential (32 x 6) + 32 single. The `summary.md` title says "Relabeled-data main study" (mislabeled); there is no reference-conditions block.

| Strategy | Ideal-acc gain (Holm) | Pref-AUC gain [CI] (Holm) |
|---|---|---|
| Uncertainty | Holm >= 0.84562 | +0.01122 (Holm 0.02339) |
| Core-set | -0.00479 (Holm 0.84562) | +0.01789 [0.00714, 0.02769] (Holm 0.00577) |
| Cluster-Margin | Holm >= 0.84562 | +0.01251 (Holm 0.05793) |
| Fisher D-opt | Holm >= 0.84562 | +0.01384 [0.00748, 0.02086] (Holm 0.00133) |

Random AUC area (mean of 6 budgets): 0.887171 (old labels) vs 0.903049 (relabeled, 2-replicate); Random accuracy 0.876256 vs 0.861282.

Comparison file `RES/oldlabels_vs_relabeled_gain_comparison.csv` (script `compare_label_versions.py`; old minus new gain, Random = mean of r0 and r1 for both):

| Strategy | AUC old-new (p, Holm) | Accuracy old-new (p, Holm) |
|---|---|---|
| Uncertainty | +0.007735 (0.0503, 0.201) | -0.002046 (Holm 1.0) |
| Core-set | +0.007712 (0.0948, 0.284) | -0.010138 (0.010146, 0.040585) |
| Cluster-Margin | +0.002101 (0.734, 1.0) | -0.004464 |
| Fisher D-opt | +0.002222 (0.653, 1.0) | -0.001581 (Holm 1.0) |

Completion report summary of this: "same accuracy conclusion; 3 of 4 strategies significant on AUC vs 1 of 4, but gains do not differ significantly between label versions" (`paper/completion_report.md`, item 18). By my reading of the table the one Holm-significant difference is core-set accuracy (-0.010138, Holm 0.040585); the completion report's sentence concerns AUC.

### 7.11 Old-significant rules `relabeled_v18_oldsig` and `_oldsig_confirm`

Purpose and rules: section 5.3. Plan with commit chronology: `paper/old_significant_strategies_plan.md` (plan before cells `ac15af05e` 2026-12-22 00:10; confirm criterion commit `50c1db819` 00:43 before confirm cells `ca0cdb656` 01:13).

Discovery (`relabeled_v18_oldsig`, 16 seeds 202, 303, 400-413; 160 cells = 10 x 16; Holm over 8 rules), ideal-accuracy AUBC gain:

| Rule | Gain | p | Holm |
|---|---|---|---|
| cluster_quota_uncertainty_lf | +0.01135 [0.0053, 0.01776] | 0.00344 | 0.0275 |
| dpp_pairs | +0.01432 | 0.00855 | 0.05984 |
| ensemble_bald | +0.01414 | 0.01468 | 0.0881 |
| badge_pairs | +0.01116 | - | 0.30517 |
| image_coverage_uncertainty | +0.00781 | - | 0.30517 |
| laplace_bald | +0.00911 | - | 0.49332 |
| ensemble_bald_decisive | +0.00595 | - | 0.76948 |
| fass_pairs | +0.00074 | - | 0.9103 |

Pref-AUC AUBC: badge +0.01049 (p 0.02247, Holm 0.17974); cluster_quota +0.007 (Holm 0.46188); the others <= +0.00507 with Holm 1.0.

Confirm (`relabeled_v18_oldsig_confirm`, seeds 414-429, 80 cells = 5 x 16, 3 rules + r0, r1; criterion fixed beforehand: Holm p < 0.05 over 3 rules on accuracy AUBC): NOT MET.

| Rule | Ideal-acc gain (p, Holm) | Pref-AUC gain (p, Holm) |
|---|---|---|
| cluster_quota_uncertainty_lf | +0.01125 [0.00037, 0.02204] (0.06334, 0.19002) | +0.0167 [0.00595, 0.02767] (0.00942, 0.02826) |
| dpp_pairs | +0.00419 (Holm 0.5038) | +0.00933 (Holm 0.59774) |
| ensemble_bald | +0.00567 (Holm 0.5038) | +0.00242 (Holm 0.7716) |

Pooled 32 seeds (`RES/oldsig_pooled_32_seeds.csv`, exploratory, optimistic because the discovery half selected the rules; Holm over 3):

| Rule | Ideal-acc gain (details) | Pref-AUC gain (Holm) |
|---|---|---|
| cluster_quota_uncertainty_lf | +0.0113 (ci_half 0.006517, p 0.001299, Holm3 0.003898) | +0.011846 (Holm 0.004176) |
| dpp_pairs | +0.009254 (Holm 0.020187) | +0.004941 (Holm 0.65634) |
| ensemble_bald | +0.009905 (Holm 0.017002) | +0.001847 (Holm 0.686523) |

Caveat: seeds 414-429 are "fresh" for these 8 rules but belong to the 32 main-study discovery seeds (202-429), since the main study used them for the 4 main strategies.

### 7.12 Justin-recipe active learning (pointer only)

`RES/relabeled_v18_justin_frozen_al`, `_300ep`, `_300ep_dev`, `_dev` use a different head training recipe and are covered in Part D. For orientation only (`relabeled_v18_justin_frozen_al_300ep/analysis`, 32 seeds): accuracy AUBC Uncertainty -0.031 (Holm 0.000), Core-set -0.001, Cluster-Margin -0.029 (Holm 0.000), Fisher +0.005 (Holm 0.407); AUC Uncertainty -0.020 (Holm 0.001), Core-set +0.001, Cluster-Margin -0.008 (Holm 0.099), Fisher +0.004 (Holm 0.261). The Justin plan (`JUSTIN_AL_ANALYSIS_PLAN.md`) states seeds 430-461 are reserved and NOT used.

### 7.13 Sanity and behavior tests

- `SC/strategy_sanity.py` / `strategy_sanity.json`: 20 of 20 checks pass (4 rules x seeds 42, 79, 123, 202, 303): selecting the entire pool returns exactly the pool (e.g., seed 42 pool 311, seed 79 pool 343).
- `code/active_learning_program/code_behavior_tests`: 266 passed (per `paper/completion_report.md`; I did not re-run).

---

## 8. Status table

| Study | Directory | Seeds | Type | State | Evidence |
|---|---|---|---|---|---|
| Recipe/convergence | `relabeled_v18_convergence`, `relabeled_v18/schedule.json` | 42, 79, 123 | development | complete | `c4f4d08b8` |
| Main (sequential) | `relabeled_v18_main` | 32 discovery | discovery, primary | complete (288 cells) | `6cfffc69c` |
| Confirmation | `relabeled_v18_confirm` | 430-461 | preregistered confirmatory | complete; criterion not met (2-rep) | `2ecc80054` before `3422d08d7` |
| Pooled | `relabeled_v18_pooled` | 64 | exploratory | complete | `697b27f20` |
| Single-shot | `relabeled_v18_single` | 32 | secondary (run after main; deviation noted) | complete | `702ea3d20` |
| Batch 5 | `relabeled_v18_batch5` | 12 | exploratory | complete (12 seeds) | - |
| ImageNet features | `relabeled_v18_imagenet` | 16 | exploratory | complete | - |
| Anchor weight 4 | `relabeled_v18_anchor4` | 16 | exploratory | complete | - |
| Anchor ablation | `relabeled_v18_anchor_ablation` | 16 | exploratory | complete (224 cells) | - |
| Split A | `relabeled_v18_splitA` | 16 | exploratory | complete | - |
| Old labels control | `oldlabels_v18_main` | 32 | control, plan before results | complete | `310d7ae0e` before `8701a0031` |
| Old-significant rules | `relabeled_v18_oldsig` | 16 | exploratory discovery | complete | `ac15af05e` |
| Old-sig confirm | `relabeled_v18_oldsig_confirm` | 414-429 | confirmatory, criterion fixed beforehand; not met | complete | `50c1db819` before `ca0cdb656` |
| Baselines | `classification_baselines/results/...` | 32 | reference | complete | - |
| Justin recipe AL | `relabeled_v18_justin_*` | 32 / dev | see Part D | see Part D | - |
| Graph strategy | - | - | postponed (per completion report) | not done | `paper/completion_report.md` |

Extra Random replicates (r2-r4) were added only to main and confirm (and thus pooled), not to the secondary studies (single, batch5, imagenet, anchor4, splitA, oldlabels, oldsig); source: `paper/completion_report.md`.

---

## 9. Open caveats and inconsistencies

Caveats stated in repo documents (`paper/results_overview.md`, `paper/completion_report.md`, `paper/experiment_protocol.md`, `paper/data_notes.md`):

1. Confirmation criterion (preregistered, 2-replicate analysis) not met; 5-replicate analysis is a post hoc sensitivity analysis.
2. Pooled analysis is exploratory and chosen after seeing both sets.
3. No validation images (all non-reference ideal images go to test); the single-shot study was run after the sequential main (deviation in `paper/experiment_protocol.md`).
4. The preference test set is small (34 groups, about 50 decisive rows per seed).
5. ViT fine-tuning uses fixed lr 2e-5 / 30 epochs, untuned (completion report).
6. Graph strategy postponed; Split A uses 16 seeds with unused validation groups.
7. The repo `ymeng3/quantum` is assumed to be Justin's (completion report).
8. Seeds 400-429 and 430-449 were also used in earlier old-label explorations (`code/ACADEMIC_REPORT_DRAFT.md` section 5.12 uses 400-429; section 5.18 graph replication uses 430-449) on a different dataset version and protocol; they nominally overlap with the reserved range 430-461.

Inconsistencies and out-of-date material I found:

1. `paper/completion_report.md` refers to overview "items 1-17" but `paper/results_overview.md` lists 18 items.
2. Overview caveat "38-60 decisive judgments per seed" vs my computed discovery range 38-66 (mean 50.34); confirm 38-58.
3. batch5 uses 12 seeds (202, 303, 400-407, 410, 411); seeds 408 and 409 are missing; the summary header prints "(202..411)" and the script header text hard-codes "rounds of 10" though the rounds are 5.
4. `oldlabels_v18_main/analysis/summary.md` is titled "Relabeled-data main study".
5. The `summary.md` files for main, confirm and pooled on disk are the 5-replicate versions; the preregistered 2-replicate numbers exist only in git history and the overview prose.
6. `compare_label_versions.py` uses Random = mean of r0 and r1 for both label versions, so its relabeled-side gains match the 2-replicate (preregistered) version, not the 5-replicate main analysis.
7. The 9 "Other"-type rows are dropped silently with Twinned; docs mention only Twinned exclusion (638 = 108 + 9 + 521). 
8. `code/active_learning_studies/pair_disjoint_not_image_disjoint/FINAL_PROTOCOL_CONFIG.json` (dataset v1.8, confidence weights Confident 1.0 / Somewhat sure 0.7, 5 seeds, budgets 10/25/50/75/100 pair groups, notes a stale fixed_settings.json 50/120) describes an older budget-aware study; it conflicts with the relabeled protocol (confidence ignored, judgments budgets 10-60).
9. OUT OF DATE documents: `README.md` "Evidence status" paragraph (declared out of date by its own "Update 2026-10-10"); `code/TECHNICAL_REPORT.md` (669 rows/179 groups, full fine-tuning, budgets in groups, 50/120 splits, historical fine-tuned results); `code/README.md` and `pair_disjoint_not_image_disjoint/README.md`, `study_description.md`, `results/README.md` (pre-relabel, Task 3a, "583/600 cells"); `paper/method_section.md` (binary labels, K=5 types including Twinned, MC-BALD; completion report says deliberately untouched); the Chinese draft section of `paper/experiment_protocol.md` (superseded by the English status table at the top; the draft says single-shot is the base unit and "old experiments all void").
10. Counts in older documents (669 rows / 179 groups) vs current 638 rows / 168 groups / 284 images (the draft report section 3.2 uses the current numbers).
11. `code/ACADEMIC_REPORT_DRAFT.md` covers earlier non-relabeled explorations (sections 5.1-5.19) and does NOT describe the relabeled main study; numbers there must not be mixed with the headline results.
12. The freeze manifest counter `excluded_test_identity_pairwise_rows` = 521 has a misleading name (see 2.5).

No statement about labeler reliability is made or implied in this digest.

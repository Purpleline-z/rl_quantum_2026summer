# Full English technical report of the repository `purpleline-z/rl_quantum_2026summer`

Status date: 2026-12-30. Branch `claude/fervent-allen-2jp1ct`. This is a **technical digest, not paper text**: it lists what was done, with which data, splits, settings and statistics, and gives the exact numbers with the file each number comes from, so that the paper can be written from this document alone. No interpretation beyond what the repository's own documents or the raw files support has been added, and no statement is made about labeler reliability (project rule).

## How this report is organised and how far to trust each part

| Part | Content | How it was produced / verified |
|---|---|---|
| **Front matter (this section)** | reading guide, glossary, one-page cross-study overview, cross-study caveats, consolidated list of inconsistencies | written last from the four parts |
| **Part A** | data, relabeling, splits, model, endpoints, statistics, and every `relabeled_v18_*` study (the headline non-Justin study) | compiled by a reading agent from the repo's files; the headline AUBC table of the main study and the main-study per-budget means were re-checked by me against `relabeled_v18_main/analysis/` (match) |
| **Part B** | all earlier AL studies (judgment-unit, group-unit endpoint, new-methods preregistrations 1–7, graph-aware selection, Task 3 / protocol bridge), the reusable pipeline and tests | compiled by a reading agent; the replication-study H2 number and the new-methods summary were spot-checked against `JUDGMENT_UNIT_REPLICATION_RESULTS.md` and `NEW_METHODS_RESULTS.md` (match). **These studies ran on the cleaned dataset "v1.8", not on "v1.8-relabeled"** (code default `RHEED_DATASET_VERSION="v1.8"`, `pairwise_active_learning_pipeline.py:170`); they are not headline-eligible under the project rules and are included for completeness |
| **Part C** | classification baselines (frozen features, fine-tuned), representation analysis, simulator / process-metadata / trajectory side studies, Justin's Classifier2 reference recipe as documented | compiled by a reading agent; the 32-seed baseline means (e.g. ImageNet ResNet-18 + logreg 0.947 ± 0.022; fine-tuned SimCLR 0.805 ± 0.194) were recomputed by me from `metrics.csv` (match) |
| **Part D** | Justin's Classifier2 reproduced with a frozen encoder: leakage audit, convergence study, convergence-adjusted classifier, augmentation-bank validation, CPU benchmark, final active-learning round | written by me; every number recomputed from raw JSON by `code/justin_classifier2_reproduction/verify_numbers.py` |

Parts A–C contain `UNCLEAR:` flags wherever the source documents are silent or contradict each other; they should be resolved by looking at the cited file, not guessed. Figures and LaTeX/CSV tables for Part D are in `code/justin_classifier2_reproduction/paper_assets/`.

## 1. One-paragraph description of the project (as the repository states it)

RHEED (reflection high-energy electron diffraction) images of an SrTiO₃ surface are classified by surface reconstruction. A **Bradley–Terry (BT) reward model** is trained on SimCLR-pretrained ResNet-18 features from **human pairwise preference judgments** ("which of the two images looks more like reconstruction X?", with outcomes 1 / 2 / tie / not_apply), together with **ideal reference images** of each reconstruction, "bad" images and growth-trajectory images. Reconstruction types used: 1×1, c(6×2), √13×√13 (RT13), HTR; "Twinned" is excluded. Two endpoints: (i) **ideal-image classification** (win-rate of an image against references of the other types; 88 reference / 56 test ideal images per seed), (ii) **held-out preference prediction** (AUC / accuracy / log-loss on decisive test pairs). The research question of the active-learning (AL) studies: *which judgments are worth acquiring next*, comparing Random, Uncertainty, Core-set, Cluster-Margin and Fisher D-optimal (and, in earlier studies, many other rules). The final round (Part D) repeats this with Justin Meng's Classifier2 training recipe.

## 2. Glossary of terms used throughout

- **Judgment**: one (image pair, reconstruction type) human outcome. **Group**: all judgments of one image pair (up to several types). **Pool**: judgments of training groups not in the initial set. **Initial set**: judgments of the 10 initial groups.
- **Split B ("classifier2-style")**: pair-level 20 % hold-out, no validation set; the split used for all headline results. **Split A**: the earlier split with a validation/utility part.
- **Discovery seeds**: 202, 303, 400–429 (32 seeds). **Dev seeds**: 42, 79, 123 (checks only). **Reserved confirmation seeds**: 430–461 — used once by the preregistered confirmation of the main relabeled study (`relabeled_v18_confirm`, Part A §7.2) and **never used by any Justin-recipe result** (Part D); older-label studies also used some seeds in 400–449 and 430–459 (see §5).
- **Budget**: number of acquired judgments beyond the initial set; main checkpoints 10, 20, 30, 40, 50, 60. **Single-shot**: each budget is selected once from the initial-set model. **Sequential**: rounds of 10 with retraining, nested selections.
- **"AUBC" (as named in the scripts)**: difference to Random of the **arithmetic mean of the six checkpoint values** — not a trapezoid area. **Random reference**: mean of 5 Random replicates (`random`, `random_r1`–`r4`); the preregistered analysis used 2 replicates (see Part A §7.1, §9).
- **Conditions A/B/C/D (Part D)**: A = all human pairwise judgments, B = none (sampler falls back to ≈ 85/15 ideal/bad), C = outcomes shuffled within type, D = A with frozen encoder and live augmentation.
- **Frozen / end-to-end**: encoder weights frozen (head trained) / encoder trained as well. **Bank (K = 32)**: 32 pre-computed augmented views per image used instead of fresh augmentation per draw.
- Statistics throughout: paired by seed; bootstrap 95 % CI over seeds; Holm correction over strategies (and, for per-budget tests, over strategies × budgets); permutation or paired-t p as stated per analysis.

## 3. One-page cross-study overview (numbers verified as described above)

1. **Main relabeled study (Part A; non-Justin head recipe; ideal-image accuracy ≈ 0.86, preference AUC ≈ 0.90–0.92)**. Discovery seeds (32), budget-average difference to Random, 5-replicate Random (`relabeled_v18_main/analysis/aubc_and_labels_saved.csv`): preference AUC — Fisher D-opt +0.0097 [+0.0037, +0.0157] (Holm 0.0146), Core-set +0.0082 [+0.0002, +0.0161] (Holm 0.155), Cluster-Margin +0.0085 [+0.0001, +0.0160] (Holm 0.155), Uncertainty +0.0016 [−0.0071, +0.0093] (Holm 0.723); ideal accuracy — all four within ±0.004, none significant (Holm 1.0). Initial-only: accuracy 0.857, AUC 0.893. The **preregistered confirmation** on the reserved seeds 430–461 (`relabeled_v18_confirm`; criterion: Holm p < 0.05 on preference-AUC budget-average over the 4 strategies) was **not met** in the preregistered 2-replicate analysis (Holm 0.071–0.082; Fisher +0.0134 [+0.0022, +0.0231], Core-set −0.0139); a post hoc 5-replicate sensitivity analysis gives Holm 0.021–0.043 (Fisher +0.0121, Cluster-Margin +0.0112, Uncertainty +0.0083, Core-set −0.0152). See Part A §7.1–7.2 and §9 for the exact statement and git history.
2. **Justin's Classifier2 recipe, frozen encoder (Part D; ideal accuracy ≈ 0.64–0.73, AUC ≈ 0.89–0.94)**: the original 30-epoch recipe is not converged; a 300-epoch recipe was chosen by a pre-registered rule and cost cap and is itself not converged under the cap. Budget-average difference to Random (ideal accuracy, sequential; 30 ep → 300 ep): Uncertainty −3.7 → −2.3, Core-set −1.1 → +0.0, Cluster-Margin −2.3 → −1.5, Fisher +0.4 → +0.0 points; no strategy is significantly better than Random on either endpoint. Fisher D-opt AUC +0.1 → +0.2 (sequential), +0.4 → +0.4 (single-shot), none significant after Holm.
3. **Classifiers on the ideal-image endpoint (same 32 seeds / splits; Parts C and D)**: ImageNet ResNet-18 + logistic regression 0.947; fine-tuned ViT-B/16 0.941; fine-tuned ImageNet ResNet-18 0.940; raw pixels + logreg 0.912; SimCLR + logreg 0.891; fine-tuned random-init ResNet-18 0.861; fine-tuned SimCLR 0.805 (sd 0.194); Justin-recipe frozen condition A: 0.674 (30 ep) / 0.746 (100) / 0.743 (300), condition B 0.772 / 0.766 / 0.789, condition C 0.539 / 0.582 / 0.650.
4. **Earlier cleaned-v1.8 studies (Part B)**: effects of acquisition rules are small and depend on the head training schedule; several preregistered confirmations succeeded for variance-reduction rules (vopt_u family, Fisher D-opt, BALD × P(decisive)) under a gentle/re-tuned head schedule and vanish under the old schedule; graph-aware selection did not meet its criterion; 14 negative/null results are listed in Part B §8.
5. **Consistent pattern across studies, stated as facts about the numbers only**: gains of acquisition rules over Random are small (a few tenths of a point to ~2 points in AUC/accuracy), depend on the head's training schedule and recipe, and in the final Justin-recipe round Uncertainty and Cluster-Margin are worse than Random on ideal accuracy.

## 4. Cross-study caveats that matter when citing numbers

- **Different head recipes in different parts.** Part A/B studies train a head with their own recipe (Part A §3.3: AdamW lr 3e-3, 3,000 steps with a convergence rule; anchor weight 0.25, bad-image weight 0.10; head dropout 0.2 in the headline `BTModel`, per Part C); Part D uses Justin's recipe (lr 1e-4, batch 16, cosine, dropout 0.1, 60/25/15 sampling). Absolute levels are therefore not comparable across Parts A/B and D.
- **Dataset versions.** Part A and Part D use `v1.8-relabeled` (80 changed outcome rows of 638; 521 rows / 168 pair groups / 284 images after excluding Twinned (108 rows) and 9 "Other" rows). Part B's studies use cleaned `v1.8` (default of the code) and are not headline-eligible. Part C family A baselines (28 test images, 5 paper seeds + 25 extra splits) use the old configuration; family B baselines (56 test images, 32 discovery seeds) are the ones comparable to Parts A and D.
- **Leakage.** Parts A and D document the content-level (SHA-256) leak audit: 13 of 35 audited seeds had byte-identical copies between a training judgment and a held-out pair. Part D removes them for all Justin runs; earlier non-Justin studies keep them (not re-run, effect unquantified).
- **A vs B confound (Part D).** Condition B differs from A in the sampling distribution, not only in the presence of human pairwise labels; the B147 control does not resolve this.
- **Convergence.** The 300-epoch frozen classifier is not converged under the cost cap; the original 30-epoch recipe is further from convergence (Part D §D6).
- **Augmentation.** Part D uses a 32-view bank; validated only on 3 dev seeds at 30 epochs.
- **End-to-end Classifier2 on this data has not been run** (CPU cost 13.9 h for A-only, 41.6 h for A/B/C extrapolated from 3-epoch measurements); a Colab recipe exists.
- **Unknown by decision**: overlap between SimCLR pre-training data and this project's test images.
- **Out-of-date documents inside the repository** (do not cite without checking): top-level `README.md` "Evidence status" paragraph; `code/TECHNICAL_REPORT.md`; `code/README.md`; the `pair_disjoint_not_image_disjoint` `README.md` and `study_description.md`; `paper/method_section.md`; the Chinese draft inside `paper/experiment_protocol.md`; `classification_baselines/README.md` (describes only the old family A).

## 5. Consolidated inconsistencies and open items reported while compiling Parts A–C (copied from the parts; resolve by reading the cited files)

Part A: the completion report says "items 1–17" but lists 18; decisive test rows per seed are 38–66 for the main study (the overview says 38–60); the batch-5 study has 12 seeds (408 and 409 missing) and its summary header prints "202..411" and "rounds of 10" although rounds are 5; the old-label control's `summary.md` is titled "Relabeled-data main study"; the 9 "Other" rows are dropped silently with Twinned; `compare_label_versions.py` uses a 2-replicate Random; `FINAL_PROTOCOL_CONFIG.json` (confidence weight 0.7, pair-group budgets) conflicts with the relabeled protocol; older old-label explorations used seeds 400–449, overlapping the reserved 430–461; the 2-replicate (preregistered) numbers for main/confirm/pooled exist only in git history and prose, the on-disk `summary.md` files are the 5-replicate regenerations.
Part B: dataset version is not stored in any manifest (inferred v1.8); graph replication and phase 2 used seeds 430–459 / 430–449 on v1.8 (unclear whether the reservation applies to that older work); Task 3a status conflicts across `study_description.md` (583/600 cells), `README.md` (all 600 complete) and `results/README.md` (583/600), and its size is 180 cells (3 seeds, SimCLR only) in the academic report vs 600 cells (5 seeds, two encoders) in the README; `NEW_METHODS_RESULTS.md` header lists preregistrations 1–6 but the body includes 7; `NEW_METHODS_LOG.md` numbers differ slightly from the generated tables (fisher_htr vs Random HTR AUC +0.0715 vs +0.0753) — the tables were treated as canonical; a stage-1 manifest lists budgets 10/25/50/75 and 3 selectors while the docs claim budgets 10–100 and 5 selectors; bridge manifest has 36 test groups but the comparison CSV totals 34; dropout is 0.2 in code and 0.1 in `pseudo code.md`; the slide narrative says ≈ 669 pairs / ≈ 300 images while the data have 638 rows / 168 groups / 284 images; in the retuned study the lr 0.003 choice at 60 judgments is probably noise.
Part C: `classification_baselines/README.md` is stale (family A only; references a nonexistent `results/table_finetune.md`); Classifier2 documents disagree on data counts (235 comparisons / 40 ideal images vs 678 comparisons / 99 ideal images) and on hold-out accuracy (71.4 % / 83.3 % vs 90.6 %); `train_unified.py:574,577` counts ties and not_apply as correct in its hold-out accuracy; `classifier2/README.md` says 6 outputs and mentions a nonexistent `classify_image.py` (code uses 5 outputs); `bradley_terry_model.py:145–177` uses a different tie/not_apply loss (margin 0.1, threshold −1) than `train_unified.py`; `preprocess_images.py` docstring says 350 % brightness but the default is 1.5; `learning_curve.py` uses 300 samples per epoch; the 5-NN numbers 0.832 / 0.884 / 0.896 (154 images incl. Twinned, 4-fold CV) are not comparable to the 5-NN numbers on the 88/56 split; the simulator study evaluates Twinned; `paper_replicate/results/static_peak_aware_reward_model_seed_042_to_303` contains only seeds 42 and 79; the SimCLR pre-training recipe is not documented anywhere in the repository (`UPSTREAM_SOURCE.md`: no pretraining source exists); the exact command that produced the family-B baseline runs is not recorded.
Part D: `JUSTIN_AL_ANALYSIS_PLAN.md` quotes "28 of 67 seeds" for the SHA-overlap phenomenon while the verified 35-seed audit gives 13 of 35 (the audit table is the reproducible number).

---


<!-- ================= PART A ================= -->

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


<!-- ================= PART B ================= -->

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


<!-- ================= PART C ================= -->

# Part C - Classification baselines, representation analysis, side studies, and Justin's Classifier2 reference recipe

Scope: English technical digest for hand-writing the paper. Read-only audit of the repository at `/home/user/rl_quantum_2026summer` (paths below are relative to that root unless they start with `/`). Numbers are copied from the cited file; numbers marked "computed here" were computed by me with pandas from the cited `metrics.csv` files (the exact recipe is given in Section 1.9). No claim about labeler reliability is made anywhere. Where documents disagree both statements are quoted. `UNCLEAR:` marks open questions.

Project conventions used in this file (from the task brief): four active types `(1 x 1)`, `c(6 x 2)`, `(sqrt13 x sqrt13)` (written `(√13 x √13)` in files; also "RT13"), `HTR`; `Twinned(2 x 1)` excluded unless stated; headline data version `v1.8-relabeled`; discovery seeds 202, 303, 400-429 (32 seeds); reserved confirmation seeds 430-461; ideal-image split 88 reference / 56 test.

---

## 0. One-paragraph orientation

The classification-baseline study asks how plain image classifiers, trained only on the absolute labels of the 88 reference ideal images (no pairwise preference labels), compare with the Bradley-Terry (BT) reward-model pipeline on the same split and the same outer-test images. There are two result families that must not be mixed: (A) an earlier family on the default `v1.8` configuration with 88 reference / 28 utility-validation / 28 outer-test images (5 "paper" seeds 42, 79, 123, 202, 303, plus 25 supplementary splits 400-424); (B) the headline family on the `v1.8-relabeled` configuration with 88 reference / 0 utility / 56 outer-test images on the 32 discovery seeds (202, 303, 400-429). Family (B) is the one to quote in the paper. The ideal-image folders are the same in both families (only the pairwise CSV differs between dataset versions, see Section 1.2), so the baselines themselves do not use any relabeled quantity; "relabeled" here identifies the run configuration used with the headline study, not different ideal labels.

---

## 1. Classification baselines (`code/active_learning_studies/classification_baselines/`)

### 1.1 Files

| Path | Role |
|---|---|
| `code/active_learning_studies/classification_baselines/README.md` | Protocol, baseline list, old-label (family A) results. Does NOT mention family B (`relabeled_v18_*`), the `prototype` head, ImageNet results or ViT; it is stale w.r.t. those (see inconsistencies, Section 8). |
| `baseline_protocol.py` | Split loader (`load_split`), heads (`1nn`, `5nn`, `logreg`, `prototype`), scoring. |
| `baseline_features.py` | Feature extractors (raw pixels, peak profile, random/SimCLR/ImageNet ResNet-18, ResNet-50, ViT-B/16) with an on-disk cache `results/features/*.npz`. |
| `run_baselines.py` | Frozen-feature runner; writes `metrics.csv` (one row per seed x extractor x head), `predictions.csv`, `unavailable.json`. |
| `finetune_baseline.py` | Supervised fine-tuning baseline (ResNet-18 from SimCLR / random / ImageNet; ViT-B/16 from ImageNet). |
| `aggregate_baselines.py` | Mean / sd / paired-difference tables (`table_*.csv/.md`). |
| `merge_finetune.py` | Merges the parallel fine-tuning folders (`relabeled_v18_finetune`, `..._part1..4`, `relabeled_v18_finetune_vit`, `..._vit_part0..4`) into `results/relabeled_v18_finetune_all` (de-duplicating on seed+extractor) and prints mean/sd/se of accuracy per model. |
| `results/` | See Section 1.5; also `results/features/*.npz` (cached features for `raw_pixels_64`, `peak_profile_24`, `random_resnet18_init0/1/2`, `simclr_resnet18`, `imagenet_resnet18`, `imagenet_resnet18_paper_norm`, `imagenet_resnet50`, `imagenet_vit_b_16`). |
| Tests | `code/active_learning_program/code_behavior_tests/test_classification_baselines.py` (10 tests: split identity-disjointness, overlap check fires, SimCLR 1-NN reproduces committed 0.871 baseline, k-NN tie-break, tabular z-score uses reference statistics only, logreg depends only on references, scoring on a known confusion matrix, random encoder deterministic per seed and 512-d, unavailable weights reported not substituted, fine-tune epoch selected on utility validation with earliest tie). Not re-run by me. |

README framing (`README.md` lines 1-3): these are "controls / reference classifiers", not competing-method baselines; raw pixels, random-weight ResNet-18 and hand-made features are lower-bound controls; classifiers use absolute reference labels, "a different supervision from pairwise preferences". The advisor "has judged the comparison of acquisition strategies (33 variants, 35 seeds) a sufficient baseline set, so the planned 'other pretrained encoders in the same Bradley-Terry pipeline' and 'CIFAR' comparisons were not run."

### 1.2 Protocol

Split (source: `baseline_protocol.py:30-39`, `README.md` "Protocol"):

- `load_split(seed)` builds `Experiment(Config(seed=seed, device="cpu", exclude_all_ideal_identities_from_pairwise=True, ...)).load_and_split()` from `code/active_learning_program/pairwise_active_learning_pipeline.py`, i.e. exactly the split used by the active-learning studies. The split is per class (`pairwise_active_learning_pipeline.py:285-312`): byte-identical images (SHA-256) are de-duplicated, files are shuffled with the seed, then `ntest = round(n * test_fraction)` go to the outer test, `nutility = round(n * utility_fraction)` to utility validation, the rest are references. `Twinned(2 x 1)` is excluded (`include_twinned=False`).
- Defaults: `RHEED_IDEAL_TEST_FRACTION=0.2`, `RHEED_IDEAL_UTILITY_FRACTION=0.2` (`pairwise_active_learning_pipeline.py:157, 171`) give 88 / 28 / 28 (family A). The relabeled study scripts set `RHEED_DATASET_VERSION=v1.8-relabeled`, `RHEED_IDEAL_TEST_FRACTION=0.4`, `RHEED_IDEAL_UTILITY_FRACTION=0` (e.g. `code/active_learning_studies/pair_disjoint_not_image_disjoint/relabeled_main_study.py:10`, `code/justin_classifier2_reproduction/frozen_adapter.py:26`), which gives 88 / 0 / 56 (family B).
- UNCLEAR: the exact command used to produce `results/relabeled_v18_frozen` and `results/relabeled_v18_finetune*` is not recorded in the baselines README or in `logs/`. That these runs used the three environment variables above is inferred from (i) `n_reference=88`, `n_test=56` in every row of those `metrics.csv` files, (ii) `finetune_baseline.py:63,66` which has an explicit "no utility-validation images (88 reference / 56 test split)" branch, and (iii) the study scripts above. I verified with a light call to `baseline_protocol.load_split(202)` under both settings that the two configurations produce (old) 88/28/28 and (new) 88/56/0 images; the 88 reference images are the same set in both (per class counts `(1 x 1)` 25, `c(6 x 2)` 25, `(√13 x √13)` 22, `HTR` 16; set equality True for all four classes), and for seeds 202 and 303 the 28 old test images are a subset (28 of 28) of the 56 new test images (check done on `predictions.csv` of both families). So family B's test set = family A's test set + family A's utility set, on the same references.
- Ideal-image population: `data/original data/STO_ideal_*` contain 41 (1x1), 42 (c6x2), 38 (RT13), 29 (HTR), 4 (Twinned) = 154 files (counted by `ls`). After SHA-256 de-duplication the four active classes have 41 / 41 / 36 / 26 = 144 images (seed 202 split: references 25/25/22/16 + family-B test 16/16/14/10).
- Test-set class composition is fixed across seeds: family A 8 / 8 / 7 / 5 (1x1, c6x2, RT13, HTR; 28 total); family B 16 / 16 / 14 / 10 (56 total). Source: `predictions.csv` of `frozen_paper_seeds` and `relabeled_v18_frozen`, `simclr_resnet18` + `1nn` rows, grouped by seed and truth (computed here). One HTR test image therefore changes HTR recall by 0.2 (family A) or 0.1 (family B).
- The ideal-image folders (`IDEAL_DIRS`, `pairwise_active_learning_pipeline.py:54-57`) do not depend on the dataset version; `dataset_version` only selects the pairwise/absolute CSV exports. Therefore the baselines are not affected by the pairwise relabeling.
- Labelled data for a baseline = reference images only (88). Hyper-parameters (logistic-regression `C`; fine-tuning epoch in family A) are chosen on references (inner CV) or on utility-validation images, never on the outer test (`README.md` "Protocol"; `baseline_protocol.py:77-85`; `finetune_baseline.py:63-67`). The outer test is scored once.
- Seeds: family A primary = 5 paper seeds (42, 79, 123, 202, 303); supplementary = 25 extra splits 400-424 (`baseline_protocol.py:23-24`), the splits overlap so sd is split-to-split variability, no significance tests attached (`README.md` "Protocol", `aggregate_baselines.py` docstring). Family B = 32 discovery seeds (202, 303, 400-429); `metrics.csv` of `relabeled_v18_frozen` and `relabeled_v18_finetune_all` both contain exactly these 32 seeds (checked here).
- Not used as primary protocol: cross-validation over all 150 images (would train on ~120 images; not comparable). The slide numbers "5-NN CV on all ideal images: raw 0.832, ImageNet ResNet-18 0.896, SimCLR 0.884" use that other protocol (`README.md` last paragraph); the same numbers are in `code/active_learning_studies/image_representation_analysis/study_description.md` (Section 2 below; those include Twinned and 4-fold CV).

Image preprocessing for the learned extractors (`baseline_features.py:32-43`, `pairwise_active_learning_pipeline.py:82-85`): `paper_transform` = grayscale -> `Resize((224,224))` -> `ToTensor` -> repeat to 3 channels -> `Normalize([.5]*3, [.25]*3)`. `imagenet_transform` = `Resize((224,224))`, `ToTensor`, repeat to 3 channels, `Normalize([0.485,0.456,0.406], [0.229,0.224,0.225])`. No augmentation anywhere in the baselines (frozen or fine-tuned).

### 1.3 Feature extractors and heads

Extractors (`baseline_features.py:94-105`):

| name | description | kind (preprocessing in `prepare`) |
|---|---|---|
| `raw_pixels_64` | 64x64 grayscale, bilinear resize, /255, flattened to 4096-d (`baseline_features.py:82-83`) | tabular (z-score with reference mean/std, then L2) |
| `peak_profile_24` | 24-d untrained horizontal/vertical intensity-profile statistics of the peak-aware paper (`paper_replicate.peak_aware_static_rheed_reward_model.RHEEDPeakFeatureExtractor`) | tabular |
| `random_resnet18_init0/1/2` | ResNet-18 (children[:-1], 512-d), random weights, `torch.manual_seed(s)` for s = 0, 1, 2, paper preprocessing | deep (L2-normalise) |
| `simclr_resnet18` | laboratory SimCLR ResNet-18 encoder, frozen, checkpoint `code/classifier2/simclr_encoder_checkpoint/simclr_resnet18_encoder.pth` (strips `encoder.` prefix, drops `projector.` keys, errors if any tensor left random; `baseline_features.py:60-65`), paper preprocessing | deep |
| `imagenet_resnet18_paper_norm` | torchvision ResNet-18 `IMAGENET1K_V1`, paper preprocessing (mean .5 / std .25) | deep |
| `imagenet_resnet18` | same weights, ImageNet preprocessing | deep |
| `imagenet_resnet50` | torchvision ResNet-50 `IMAGENET1K_V2`, fc removed, ImageNet preprocessing | deep |
| `imagenet_vit_b_16` | torchvision ViT-B/16 `IMAGENET1K_V1`, heads removed (768-d), ImageNet preprocessing | deep |

Heads fit on references only (`baseline_protocol.py:66-106`):

- `1nn`: cosine similarity to references (L2-normalised features), argmax. `5nn`: cosine, majority vote of 5 nearest, ties broken by summed similarity.
- `logreg`: features z-scored with reference mean/std (`+1e-8`); if dimension > 1024 (raw pixels, 4096-d) PCA to `min(64, n_ref-1)` components fitted on references; `C` chosen from `(0.01, 0.1, 1.0, 10.0, 100.0)` by 5-fold stratified CV inside the references (`random_state=seed`; smallest `C` among ties); `LogisticRegression(C=c, max_iter=5000)` (L2, lbfgs default); run on raw (not L2-normalised) features for deep extractors (`run_baselines.py:55`).
- `prototype`: nearest class prototype, cosine to the L2-normalised mean of each class's L2-normalised reference features (`baseline_protocol.py:99-103`). Present in family B only (not in the README head list `1nn,5nn,logreg`, which is the default of `run_baselines.py:33`; `prototype` was added later, commit "Protocol status section, prototype baseline head").
- Metrics (`baseline_protocol.py:110-120`): accuracy, per-class recall, `HTR_precision`, `HTR_recall`, macro-F1 (nan-mean of per-class F1), balanced accuracy (mean per-class recall). Per-test-image predictions are stored in `predictions.csv`.

Fine-tuning recipe (`finetune_baseline.py:28-69`): ResNet-18 encoder (children[:-1]) + `Flatten` + `Linear(512, 4)`; or ViT-B/16 (heads removed) + `Linear(768, 4)`. Loss: cross-entropy on the 88 references only. Optimiser: AdamW, `lr=1e-4`, `weight_decay=1e-4`, batch size 16, `MAX_EPOCHS=30`, no LR schedule, no gradient clipping, no data augmentation; reference order reshuffled every epoch (`torch.randperm`), batches of size < 2 skipped (BatchNorm). ViT: `lr=2e-5` ("usual for ViT fine-tuning; fixed, not tuned", line 51), ImageNet preprocessing. All parameters (encoder + head) are trained. `torch.manual_seed(seed)` and `np.random.seed(seed)` are set per split seed (line 48); the random-weight encoder uses the same seed (`resnet18_encoder("random", seed)`).
Epoch selection: family A (utility images exist) - after each epoch evaluate utility-validation accuracy; keep the state at the best epoch (strict `>`, earliest wins), test once at that epoch. Family B (no utility images) - train the full 30 epochs and report epoch 30 (`finetune_baseline.py:63,66`; `selected_epoch = 30` and `utility_accuracy = NaN` for all 128 rows of `relabeled_v18_finetune_all/metrics.csv`, checked here). `paper/results_overview.md:48`: "30 epochs fixed (no validation set)".
Initialisations used: `simclr` (local checkpoint), `random`, `imagenet` (ResNet-18 ImageNet weights with the paper preprocessing, because `load_tensors` uses `paper_transform` unless `vit`; row name `finetune_imagenet_resnet18`), `vit_imagenet` (row name `finetune_imagenet_vit_b_16`). Family A has only `simclr` and `random`; family B has all four.

### 1.4 Execution status of weights

- Family A folders `frozen_paper_seeds`, `frozen_extra_seeds` have `unavailable.json` listing `imagenet_resnet18`, `imagenet_resnet18_paper_norm`, `imagenet_resnet50`, `imagenet_vit_b_16` as unavailable ("Tunnel connection failed: 403 Forbidden"); hence the old tables carry the note "Not run (weights could not be downloaded in this environment)". DINOv2 and CLIP extractors "are not written yet" (`README.md`).
- Family B folder `relabeled_v18_frozen/unavailable.json` is `[]`: all 10 extractors ran (1280 rows = 32 seeds x 10 extractors x 4 heads). So the ImageNet baselines exist only in family B.

### 1.5 Result folders

| Folder (under `results/`) | Family | Seeds | n_ref / n_test | Content |
|---|---|---|---|---|
| `frozen_paper_seeds/` | A | 42, 79, 123, 202, 303 | 88 / 28 | 90 rows (6 extractors x 3 heads x 5 seeds) |
| `frozen_extra_seeds/` | A | 400-424 (25 seeds) | 88 / 28 | 450 rows (6 x 3 x 25) |
| `finetune_paper_seeds/` | A | 42, 79, 123, 202, 303 | 88 / 28 | 10 rows (SimCLR, random) |
| `table_paper_seeds.{csv,md}`, `table_paper_seeds_with_finetune.{csv,md}`, `table_all_30_splits.{csv,md}` | A | 5 / 5 / 30 | 28 | aggregated tables |
| `relabeled_v18_frozen/` | B | 202, 303, 400-429 (32) | 88 / 56 | 1280 rows (10 extractors x 4 heads x 32 seeds) |
| `relabeled_v18_finetune/`, `_part1..4/` | B | partial folders (14, 5, 5, 4, 4 seeds) | 88 / 56 | ResNet-18 x {ImageNet, random, SimCLR}; merged into `_all` |
| `relabeled_v18_finetune_vit/`, `_vit_part0..4/` | B | partial folders (4, 7, 7, 7, 4, 3 seeds) | 88 / 56 | ViT-B/16 |
| `relabeled_v18_finetune_all/` | B | 32 seeds | 88 / 56 | 128 rows = 32 seeds x 4 fine-tuned models |

Pointers: `README.md` also names `results/table_finetune.md`; that file does not exist in `results/` (see Section 8).
Consumers of the B-family files: `paper/results_overview.md:9, 25, 40`, `paper/completion_report.md:24`, `code/justin_classifier2_reproduction/paired_analysis.py:36`, `code/justin_classifier2_reproduction/make_paper_assets.py:49`.

### 1.6 FAMILY B (headline): relabeled v1.8 configuration, 32 discovery seeds, 56 test images

Source: `results/relabeled_v18_frozen/metrics.csv` (frozen heads) and `results/relabeled_v18_finetune_all/metrics.csv` (fine-tuning). n = 32 seeds per row (202, 303, 400-429). Entries are mean ± sd (sample sd, `ddof=1`) across the 32 seeds of the per-seed value (per-seed accuracy = n_correct / 56). Standard error of a mean = sd / sqrt(32) = sd x 0.1768. Computed here (recipe in Section 1.9). Sorted by mean accuracy, descending. "balanced acc" = mean per-class recall; HTR precision/recall as defined in `baseline_protocol.py:110-120`.

| rank | extractor | head | n | accuracy | macro-F1 | balanced acc | HTR recall | HTR precision |
|---|---|---|---|---|---|---|---|---|
| 1 | imagenet_resnet18 | logreg | 32 | 0.947 ± 0.022 | 0.947 ± 0.024 | 0.949 ± 0.022 | 0.981 ± 0.040 | 0.954 ± 0.067 |
| 2 | finetune_imagenet_vit_b_16 | finetune_ce | 32 | 0.941 ± 0.028 | 0.938 ± 0.032 | 0.941 ± 0.029 | 0.950 ± 0.072 | 0.916 ± 0.082 |
| 3 | imagenet_vit_b_16 | logreg | 32 | 0.941 ± 0.025 | 0.938 ± 0.027 | 0.940 ± 0.027 | 0.947 ± 0.067 | 0.917 ± 0.086 |
| 4 | imagenet_resnet18_paper_norm | logreg | 32 | 0.940 ± 0.025 | 0.940 ± 0.027 | 0.942 ± 0.025 | 0.984 ± 0.037 | 0.952 ± 0.069 |
| 5 | finetune_imagenet_resnet18 | finetune_ce | 32 | 0.940 ± 0.024 | 0.938 ± 0.023 | 0.938 ± 0.025 | 0.919 ± 0.069 | 0.962 ± 0.051 |
| 6 | imagenet_resnet18 | 1nn | 32 | 0.935 ± 0.029 | 0.936 ± 0.029 | 0.937 ± 0.029 | 0.966 ± 0.048 | 0.968 ± 0.045 |
| 7 | imagenet_resnet18_paper_norm | 1nn | 32 | 0.934 ± 0.028 | 0.935 ± 0.029 | 0.936 ± 0.029 | 0.969 ± 0.047 | 0.968 ± 0.045 |
| 8 | imagenet_resnet50 | logreg | 32 | 0.930 ± 0.029 | 0.925 ± 0.033 | 0.928 ± 0.034 | 0.928 ± 0.130 | 0.906 ± 0.082 |
| 9 | imagenet_vit_b_16 | 1nn | 32 | 0.926 ± 0.027 | 0.924 ± 0.028 | 0.924 ± 0.028 | 0.928 ± 0.068 | 0.928 ± 0.073 |
| 10 | imagenet_resnet50 | 1nn | 32 | 0.926 ± 0.028 | 0.924 ± 0.030 | 0.925 ± 0.029 | 0.931 ± 0.074 | 0.932 ± 0.077 |
| 11 | imagenet_vit_b_16 | 5nn | 32 | 0.917 ± 0.034 | 0.914 ± 0.040 | 0.916 ± 0.035 | 0.925 ± 0.080 | 0.904 ± 0.115 |
| 12 | imagenet_resnet18 | 5nn | 32 | 0.916 ± 0.038 | 0.912 ± 0.041 | 0.913 ± 0.040 | 0.906 ± 0.111 | 0.923 ± 0.113 |
| 13 | imagenet_resnet18_paper_norm | 5nn | 32 | 0.914 ± 0.040 | 0.910 ± 0.043 | 0.911 ± 0.041 | 0.906 ± 0.111 | 0.916 ± 0.119 |
| 14 | raw_pixels_64 | logreg | 32 | 0.912 ± 0.031 | 0.908 ± 0.034 | 0.909 ± 0.033 | 0.900 ± 0.080 | 0.909 ± 0.109 |
| 15 | random_resnet18_init2 | logreg | 32 | 0.905 ± 0.033 | 0.894 ± 0.038 | 0.892 ± 0.039 | 0.791 ± 0.130 | 0.880 ± 0.109 |
| 16 | random_resnet18_init1 | logreg | 32 | 0.905 ± 0.035 | 0.894 ± 0.043 | 0.895 ± 0.042 | 0.825 ± 0.148 | 0.863 ± 0.113 |
| 17 | random_resnet18_init2 | 1nn | 32 | 0.902 ± 0.035 | 0.892 ± 0.040 | 0.891 ± 0.039 | 0.809 ± 0.117 | 0.894 ± 0.097 |
| 18 | raw_pixels_64 | 1nn | 32 | 0.902 ± 0.038 | 0.893 ± 0.042 | 0.893 ± 0.041 | 0.831 ± 0.120 | 0.895 ± 0.094 |
| 19 | random_resnet18_init0 | logreg | 32 | 0.902 ± 0.033 | 0.893 ± 0.037 | 0.894 ± 0.037 | 0.850 ± 0.127 | 0.844 ± 0.121 |
| 20 | random_resnet18_init0 | 1nn | 32 | 0.901 ± 0.031 | 0.890 ± 0.036 | 0.888 ± 0.037 | 0.784 ± 0.127 | 0.895 ± 0.093 |
| 21 | random_resnet18_init1 | 1nn | 32 | 0.892 ± 0.031 | 0.882 ± 0.035 | 0.880 ± 0.036 | 0.800 ± 0.122 | 0.888 ± 0.095 |
| 22 | imagenet_resnet50 | 5nn | 32 | 0.891 ± 0.032 | 0.886 ± 0.034 | 0.884 ± 0.032 | 0.838 ± 0.079 | 0.900 ± 0.115 |
| 23 | simclr_resnet18 | logreg | 32 | 0.891 ± 0.039 | 0.880 ± 0.042 | 0.880 ± 0.041 | 0.803 ± 0.103 | 0.828 ± 0.125 |
| 24 | peak_profile_24 | logreg | 32 | 0.889 ± 0.030 | 0.878 ± 0.035 | 0.876 ± 0.034 | 0.759 ± 0.107 | 0.861 ± 0.129 |
| 25 | simclr_resnet18 | 5nn | 32 | 0.883 ± 0.041 | 0.871 ± 0.044 | 0.875 ± 0.042 | 0.834 ± 0.121 | 0.767 ± 0.116 |
| 26 | simclr_resnet18 | 1nn | 32 | 0.879 ± 0.036 | 0.867 ± 0.042 | 0.869 ± 0.042 | 0.809 ± 0.112 | 0.793 ± 0.117 |
| 27 | random_resnet18_init2 | 5nn | 32 | 0.874 ± 0.035 | 0.862 ± 0.042 | 0.860 ± 0.042 | 0.753 ± 0.154 | 0.895 ± 0.119 |
| 28 | peak_profile_24 | 1nn | 32 | 0.871 ± 0.030 | 0.853 ± 0.037 | 0.853 ± 0.032 | 0.728 ± 0.120 | 0.805 ± 0.114 |
| 29 | random_resnet18_init1 | 5nn | 32 | 0.865 ± 0.042 | 0.852 ± 0.047 | 0.855 ± 0.043 | 0.806 ± 0.122 | 0.825 ± 0.136 |
| 30 | finetune_random_resnet18 | finetune_ce | 32 | 0.861 ± 0.090 | 0.848 ± 0.097 | 0.848 ± 0.092 | 0.731 ± 0.184 | 0.833 ± 0.126 |
| 31 | random_resnet18_init0 | 5nn | 32 | 0.859 ± 0.038 | 0.844 ± 0.045 | 0.846 ± 0.044 | 0.775 ± 0.150 | 0.789 ± 0.117 |
| 32 | raw_pixels_64 | 5nn | 32 | 0.848 ± 0.034 | 0.831 ± 0.040 | 0.835 ± 0.040 | 0.775 ± 0.139 | 0.769 ± 0.119 |
| 33 | peak_profile_24 | 5nn | 32 | 0.842 ± 0.043 | 0.821 ± 0.049 | 0.826 ± 0.046 | 0.722 ± 0.143 | 0.715 ± 0.118 |
| 34 | imagenet_vit_b_16 | prototype | 32 | 0.834 ± 0.053 | 0.830 ± 0.057 | 0.835 ± 0.060 | 0.875 ± 0.176 | 0.761 ± 0.128 |
| 35 | imagenet_resnet50 | prototype | 32 | 0.821 ± 0.055 | 0.799 ± 0.071 | 0.808 ± 0.069 | 0.769 ± 0.221 | 0.709 ± 0.154 |
| 36 | finetune_simclr_resnet18 | finetune_ce | 32 | 0.805 ± 0.194 | 0.781 ± 0.223 | 0.795 ± 0.192 | 0.691 ± 0.272 | 0.831 ± 0.230 |
| 37 | imagenet_resnet18_paper_norm | prototype | 32 | 0.776 ± 0.077 | 0.760 ± 0.089 | 0.764 ± 0.092 | 0.719 ± 0.262 | 0.673 ± 0.176 |
| 38 | imagenet_resnet18 | prototype | 32 | 0.758 ± 0.076 | 0.736 ± 0.090 | 0.740 ± 0.092 | 0.631 ± 0.264 | 0.640 ± 0.178 |
| 39 | raw_pixels_64 | prototype | 32 | 0.703 ± 0.069 | 0.684 ± 0.081 | 0.687 ± 0.084 | 0.528 ± 0.301 | 0.606 ± 0.173 |
| 40 | peak_profile_24 | prototype | 32 | 0.592 ± 0.056 | 0.555 ± 0.064 | 0.563 ± 0.056 | 0.303 ± 0.112 | 0.491 ± 0.192 |
| 41 | simclr_resnet18 | prototype | 32 | 0.541 ± 0.089 | 0.484 ± 0.116 | 0.522 ± 0.087 | 0.353 ± 0.095 | 0.386 ± 0.194 |
| 42 | random_resnet18_init2 | prototype | 32 | 0.509 ± 0.031 | 0.422 ± 0.035 | 0.477 ± 0.034 | 0.338 ± 0.110 | 0.525 ± 0.163 |
| 43 | random_resnet18_init1 | prototype | 32 | 0.508 ± 0.028 | 0.422 ± 0.032 | 0.476 ± 0.031 | 0.341 ± 0.101 | 0.556 ± 0.155 |
| 44 | random_resnet18_init0 | prototype | 32 | 0.507 ± 0.029 | 0.421 ± 0.034 | 0.476 ± 0.032 | 0.338 ± 0.110 | 0.525 ± 0.163 |

Per-class recall (mean over the 32 seeds; computed here from the `recall[...]` columns of the same files; same ordering as above):

| extractor | head | (1x1) | c(6x2) | (√13) | HTR |
|---|---|---|---|---|---|
| imagenet_resnet18 | logreg | 0.980 | 0.930 | 0.904 | 0.981 |
| finetune_imagenet_vit_b_16 | finetune_ce | 0.979 | 0.922 | 0.913 | 0.950 |
| imagenet_vit_b_16 | logreg | 0.973 | 0.936 | 0.906 | 0.947 |
| imagenet_resnet18_paper_norm | logreg | 0.975 | 0.922 | 0.888 | 0.984 |
| finetune_imagenet_resnet18 | finetune_ce | 0.973 | 0.918 | 0.942 | 0.919 |
| imagenet_resnet18 | 1nn | 0.973 | 0.918 | 0.891 | 0.966 |
| imagenet_resnet18_paper_norm | 1nn | 0.973 | 0.916 | 0.886 | 0.969 |
| imagenet_resnet50 | logreg | 0.990 | 0.916 | 0.877 | 0.928 |
| imagenet_vit_b_16 | 1nn | 0.973 | 0.941 | 0.855 | 0.928 |
| imagenet_resnet50 | 1nn | 0.973 | 0.910 | 0.886 | 0.931 |
| imagenet_vit_b_16 | 5nn | 0.967 | 0.930 | 0.842 | 0.925 |
| imagenet_resnet18 | 5nn | 0.971 | 0.918 | 0.857 | 0.906 |
| imagenet_resnet18_paper_norm | 5nn | 0.971 | 0.918 | 0.850 | 0.906 |
| raw_pixels_64 | logreg | 0.973 | 0.914 | 0.848 | 0.900 |
| random_resnet18_init2 | logreg | 1.000 | 0.920 | 0.859 | 0.791 |
| random_resnet18_init1 | logreg | 0.996 | 0.920 | 0.839 | 0.825 |
| random_resnet18_init2 | 1nn | 1.000 | 0.945 | 0.808 | 0.809 |
| raw_pixels_64 | 1nn | 1.000 | 0.920 | 0.819 | 0.831 |
| random_resnet18_init0 | logreg | 0.990 | 0.918 | 0.819 | 0.850 |
| random_resnet18_init0 | 1nn | 1.000 | 0.938 | 0.830 | 0.784 |
| random_resnet18_init1 | 1nn | 1.000 | 0.924 | 0.797 | 0.800 |
| imagenet_resnet50 | 5nn | 0.973 | 0.904 | 0.821 | 0.838 |
| simclr_resnet18 | logreg | 0.975 | 0.918 | 0.826 | 0.803 |
| peak_profile_24 | logreg | 0.973 | 0.918 | 0.853 | 0.759 |
| simclr_resnet18 | 5nn | 0.977 | 0.918 | 0.772 | 0.834 |
| simclr_resnet18 | 1nn | 1.000 | 0.912 | 0.754 | 0.809 |
| random_resnet18_init2 | 5nn | 1.000 | 0.918 | 0.768 | 0.753 |
| peak_profile_24 | 1nn | 1.000 | 0.949 | 0.737 | 0.728 |
| random_resnet18_init1 | 5nn | 0.986 | 0.918 | 0.708 | 0.806 |
| finetune_random_resnet18 | finetune_ce | 0.947 | 0.879 | 0.835 | 0.731 |
| random_resnet18_init0 | 5nn | 0.994 | 0.918 | 0.699 | 0.775 |
| raw_pixels_64 | 5nn | 1.000 | 0.910 | 0.654 | 0.775 |
| peak_profile_24 | 5nn | 0.986 | 0.904 | 0.690 | 0.722 |
| imagenet_vit_b_16 | prototype | 0.793 | 0.930 | 0.743 | 0.875 |
| imagenet_resnet50 | prototype | 0.984 | 0.924 | 0.554 | 0.769 |
| finetune_simclr_resnet18 | finetune_ce | 0.848 | 0.801 | 0.842 | 0.691 |
| imagenet_resnet18_paper_norm | prototype | 0.828 | 0.939 | 0.571 | 0.719 |
| imagenet_resnet18 | prototype | 0.822 | 0.941 | 0.565 | 0.631 |
| raw_pixels_64 | prototype | 0.582 | 0.920 | 0.719 | 0.528 |
| peak_profile_24 | prototype | 0.562 | 0.850 | 0.536 | 0.303 |
| simclr_resnet18 | prototype | 0.293 | 0.936 | 0.507 | 0.353 |
| random_resnet18_init2 | prototype | 0.568 | 1.000 | 0.002 | 0.338 |
| random_resnet18_init1 | prototype | 0.562 | 1.000 | 0.002 | 0.341 |
| random_resnet18_init0 | prototype | 0.562 | 1.000 | 0.002 | 0.338 |

Distribution of the fine-tuned models (same source, computed here):

| model | n seeds | mean | sd | median | min | max | seeds <0.6 | seeds <0.8 |
|---|---|---|---|---|---|---|---|---|
| finetune_imagenet_resnet18 | 32 | 0.940 | 0.024 | 0.946 | 0.857 | 0.964 | 0 | 0 |
| finetune_imagenet_vit_b_16 | 32 | 0.941 | 0.028 | 0.946 | 0.839 | 0.982 | 0 | 0 |
| finetune_random_resnet18 | 32 | 0.861 | 0.090 | 0.875 | 0.500 | 0.946 | 1 | 2 |
| finetune_simclr_resnet18 | 32 | 0.805 | 0.194 | 0.893 | 0.250 | 0.964 | 4 | 9 |

Fine-tuned SimCLR ResNet-18 is highly unstable: seeds 412, 411, 408, 419 give accuracy 0.250, 0.304, 0.375, 0.446 (n_correct 14, 17, 21, 25 of 56), seed 423 gives 0.643, seed 202 gives 0.696 (from `relabeled_v18_finetune_all/metrics.csv`). The description in `paper/results_overview.md:25` ("large spread for SimCLR, sd 0.19") matches (sd 0.194 here).

Cross-check with `paper/results_overview.md` (line 25): ImageNet ResNet-18 + logreg 0.947, ViT-B/16 0.941 (both frozen+logreg and fine-tuned), ResNet-50 0.930, raw pixels + logreg 0.912, SimCLR + logreg 0.891 (1-NN 0.879), fine-tuned ResNet-18 from ImageNet 0.940, from random 0.861, from SimCLR 0.805. All of these agree with the table above. Item 1 of `results_overview.md` quotes "anchors only 0.891" for the reward model, which equals the SimCLR + logreg mean 0.891 here (stated in `results_overview.md:40`: "anchors only vs SimCLR+logistic regression 0.0 (+-1.1)").

Selected paired differences between baselines (computed here: per-seed difference of the 32 accuracies; mean, sd of difference, SE = sd/sqrt(32); counts are seeds with difference >0 / <0 / =0):

| contrast (A - B) | mean diff | sd | SE | seeds + / - / 0 |
|---|---|---|---|---|
| ImageNet ResNet-18 logreg - SimCLR logreg | +0.0564 | 0.0380 | 0.0067 | 28 / 1 / 3 |
| ImageNet ResNet-18 logreg - raw pixels logreg | +0.0352 | 0.0347 | 0.0061 | 24 / 3 / 5 |
| SimCLR logreg - raw pixels logreg | -0.0212 | 0.0474 | 0.0084 | 10 / 18 / 4 |
| SimCLR logreg - SimCLR 1-NN | +0.0112 | 0.0303 | 0.0054 | 19 / 7 / 6 |
| SimCLR logreg - random ResNet-18 (init0) logreg | -0.0112 | 0.0442 | 0.0078 | 10 / 17 / 5 |
| fine-tuned ViT-B/16 - fine-tuned ImageNet ResNet-18 | +0.0011 | 0.0301 | 0.0053 | 12 / 13 / 7 |
| fine-tuned ImageNet ResNet-18 - ImageNet ResNet-18 logreg | -0.0073 | 0.0231 | 0.0041 | 7 / 15 / 10 |
| fine-tuned SimCLR ResNet-18 - SimCLR logreg | -0.0859 | 0.2027 | 0.0358 | 14 / 17 / 1 |

(`paper/results_overview.md:25` reports the ViT vs fine-tuned ImageNet ResNet-18 difference as "+0.1 +- 0.5 points", consistent with +0.0011 and SE 0.0053. Seeds are random re-partitions of the same 144 images, so test sets overlap across seeds; the SE treats seeds as independent and is therefore only indicative.)

Mean of the three random-weight ResNet-18 initialisations (computed here): logreg 0.9036 (average of the three per-init means 0.902, 0.905, 0.905); 1-NN init0/1/2 = 0.901 / 0.892 / 0.902 (table above).

Reward model vs these baselines (quoted from `paper/results_overview.md:25, 40`, not recomputed here): reward model with pair labels "0.86-0.88"; reward-model-minus-baseline paired differences (points, 95% CI): anchors only vs SimCLR+logreg 0.0 (+-1.1), vs ImageNet ResNet-18+logreg -5.6 (+-1.2), vs raw pixels -2.1 (+-1.5); Random with 60 judgments vs ImageNet ResNet-18+logreg -9.0 (+-1.8); Fisher D-optimal with 60 judgments -8.0 (+-1.6) (source cited there: `results/relabeled_v18_main/analysis/reward_model_vs_baselines.csv`, which lives in the pair-disjoint study folder, outside my slice).

### 1.7 FAMILY A (earlier): default v1.8 configuration, 28 test images

All numbers from `results/table_paper_seeds_with_finetune.csv/.md`, `results/table_all_30_splits.csv/.md` (written by `aggregate_baselines.py`; `mean ± sd` are over splits, sd with `ddof=1`; "Δacc vs simclr 1nn" is the mean of per-seed paired differences to the `simclr_resnet18 + 1nn` row; "better/worse" counts splits). Column re-formatting only; values are those of the CSVs.

**1.7.1 Five paper seeds (42, 79, 123, 202, 303), 88 reference / 28 test, frozen heads + fine-tuning** (`results/table_paper_seeds_with_finetune.csv`; the frozen-only version is `table_paper_seeds.csv`, identical rows without the two fine-tuned rows):

| extractor | head | n_splits | accuracy | macro-F1 | HTR recall | HTR precision | Δacc vs simclr 1nn | better/worse splits |
|---|---|---|---|---|---|---|---|---|
| random_resnet18_init0 | logreg | 5 | 0.907 ± 0.048 | 0.898 ± 0.047 | 0.80 ± 0.14 | 0.90 ± 0.15 | +0.036 | 3 / 1 |
| random_resnet18_init0 | 1nn | 5 | 0.900 ± 0.039 | 0.883 ± 0.050 | 0.68 ± 0.18 | 0.92 ± 0.11 | +0.029 | 3 / 2 |
| finetune_simclr_resnet18 | finetune_ce | 5 | 0.893 ± 0.051 | 0.880 ± 0.059 | 0.76 ± 0.22 | 0.90 ± 0.14 | +0.021 | 3 / 2 |
| random_resnet18_init1 | logreg | 5 | 0.886 ± 0.016 | 0.872 ± 0.018 | 0.76 ± 0.17 | 0.86 ± 0.13 | +0.014 | 3 / 1 |
| random_resnet18_init2 | 1nn | 5 | 0.886 ± 0.064 | 0.870 ± 0.078 | 0.72 ± 0.23 | 0.85 ± 0.14 | +0.014 | 3 / 2 |
| raw_pixels_64 | logreg | 5 | 0.886 ± 0.030 | 0.879 ± 0.032 | 0.88 ± 0.18 | 0.88 ± 0.12 | +0.014 | 3 / 2 |
| random_resnet18_init1 | 1nn | 5 | 0.886 ± 0.047 | 0.872 ± 0.056 | 0.72 ± 0.23 | 0.92 ± 0.11 | +0.014 | 3 / 2 |
| raw_pixels_64 | 1nn | 5 | 0.879 ± 0.054 | 0.865 ± 0.066 | 0.72 ± 0.23 | 0.92 ± 0.11 | +0.007 | 3 / 2 |
| simclr_resnet18 | 1nn | 5 | 0.871 ± 0.041 | 0.856 ± 0.046 | 0.76 ± 0.09 | 0.80 ± 0.18 | +0.000 | 0 / 0 |
| peak_profile_24 | 1nn | 5 | 0.871 ± 0.041 | 0.843 ± 0.050 | 0.60 ± 0.20 | 0.85 ± 0.20 | +0.000 | 1 / 2 |
| peak_profile_24 | logreg | 5 | 0.864 ± 0.085 | 0.850 ± 0.099 | 0.68 ± 0.27 | 0.96 ± 0.09 | -0.007 | 2 / 2 |
| peak_profile_24 | 5nn | 5 | 0.857 ± 0.025 | 0.833 ± 0.029 | 0.60 ± 0.14 | 0.74 ± 0.16 | -0.014 | 0 / 2 |
| simclr_resnet18 | 5nn | 5 | 0.857 ± 0.036 | 0.836 ± 0.047 | 0.72 ± 0.18 | 0.70 ± 0.19 | -0.014 | 1 / 3 |
| random_resnet18_init2 | logreg | 5 | 0.857 ± 0.051 | 0.835 ± 0.065 | 0.64 ± 0.22 | 0.88 ± 0.11 | -0.014 | 3 / 2 |
| simclr_resnet18 | logreg | 5 | 0.850 ± 0.047 | 0.827 ± 0.064 | 0.64 ± 0.22 | 0.69 ± 0.21 | -0.021 | 2 / 3 |
| random_resnet18_init1 | 5nn | 5 | 0.850 ± 0.053 | 0.823 ± 0.066 | 0.56 ± 0.22 | 0.87 ± 0.18 | -0.021 | 1 / 3 |
| random_resnet18_init0 | 5nn | 5 | 0.843 ± 0.020 | 0.812 ± 0.030 | 0.52 ± 0.18 | 0.82 ± 0.17 | -0.029 | 1 / 3 |
| random_resnet18_init2 | 5nn | 5 | 0.836 ± 0.041 | 0.806 ± 0.052 | 0.52 ± 0.18 | 0.87 ± 0.18 | -0.036 | 1 / 3 |
| raw_pixels_64 | 5nn | 5 | 0.814 ± 0.030 | 0.783 ± 0.041 | 0.52 ± 0.18 | 0.75 ± 0.23 | -0.057 | 0 / 3 |
| finetune_random_resnet18 | finetune_ce | 5 | 0.807 ± 0.070 | 0.777 ± 0.090 | 0.60 ± 0.32 | 0.78 ± 0.21 | -0.064 | 1 / 3 |

Not run (weights not downloadable): `imagenet_resnet18`, `imagenet_resnet18_paper_norm`, `imagenet_resnet50`, `imagenet_vit_b_16`.

Per-seed fine-tuning results (family A, `results/finetune_paper_seeds/metrics.csv`; epoch selected on 28 utility-validation images; full precision in the CSV):

| seed | extractor | n_reference | n_test | accuracy | macro_f1 | HTR_recall | selected_epoch | utility_accuracy |
|---|---|---|---|---|---|---|---|---|
| 42 | finetune_simclr_resnet18 | 88 | 28 | 0.8214 | 0.7862 | 0.4 | 6 | 0.9286 |
| 42 | finetune_random_resnet18 | 88 | 28 | 0.7857 | 0.7661 | 0.6 | 11 | 0.9286 |
| 79 | finetune_simclr_resnet18 | 88 | 28 | 0.9286 | 0.9167 | 1.0 | 13 | 0.9643 |
| 79 | finetune_random_resnet18 | 88 | 28 | 0.8571 | 0.8338 | 0.8 | 9 | 0.9286 |
| 123 | finetune_simclr_resnet18 | 88 | 28 | 0.9286 | 0.9143 | 0.8 | 25 | 0.9286 |
| 123 | finetune_random_resnet18 | 88 | 28 | 0.7143 | 0.6464 | 0.2 | 10 | 0.7857 |
| 202 | finetune_simclr_resnet18 | 88 | 28 | 0.9286 | 0.9243 | 0.8 | 19 | 0.9643 |
| 202 | finetune_random_resnet18 | 88 | 28 | 0.8929 | 0.884 | 1.0 | 9 | 0.8929 |
| 303 | finetune_simclr_resnet18 | 88 | 28 | 0.8571 | 0.8567 | 0.8 | 20 | 0.8929 |
| 303 | finetune_random_resnet18 | 88 | 28 | 0.7857 | 0.755 | 0.4 | 30 | 0.8929 |

README statements about these (verified against the CSV here): selected epochs range from 6 to 30; random-weight fine-tune accuracy ranges 0.714-0.893 ("0.71 to 0.89").

**1.7.2 Thirty splits (seeds 42, 79, 123, 202, 303 + 400-424), frozen heads only, 88 / 28** (`results/table_all_30_splits.csv`):

| extractor | head | n_splits | accuracy | macro-F1 | HTR recall | HTR precision | Δacc vs simclr 1nn | better/worse splits |
|---|---|---|---|---|---|---|---|---|
| raw_pixels_64 | logreg | 30 | 0.914 ± 0.045 | 0.909 ± 0.048 | 0.90 ± 0.11 | 0.90 ± 0.13 | +0.037 | 20 / 7 |
| random_resnet18_init1 | logreg | 30 | 0.906 ± 0.044 | 0.895 ± 0.056 | 0.84 ± 0.17 | 0.85 ± 0.15 | +0.029 | 17 / 5 |
| random_resnet18_init0 | 1nn | 30 | 0.905 ± 0.044 | 0.892 ± 0.053 | 0.78 ± 0.16 | 0.89 ± 0.12 | +0.027 | 19 / 7 |
| raw_pixels_64 | 1nn | 30 | 0.902 ± 0.053 | 0.892 ± 0.061 | 0.81 ± 0.16 | 0.90 ± 0.12 | +0.025 | 19 / 4 |
| random_resnet18_init2 | 1nn | 30 | 0.900 ± 0.054 | 0.888 ± 0.062 | 0.79 ± 0.15 | 0.89 ± 0.13 | +0.023 | 18 / 5 |
| random_resnet18_init0 | logreg | 30 | 0.900 ± 0.038 | 0.889 ± 0.046 | 0.83 ± 0.17 | 0.84 ± 0.15 | +0.023 | 15 / 5 |
| random_resnet18_init2 | logreg | 30 | 0.895 ± 0.050 | 0.880 ± 0.058 | 0.76 ± 0.18 | 0.86 ± 0.14 | +0.018 | 15 / 5 |
| random_resnet18_init1 | 1nn | 30 | 0.894 ± 0.043 | 0.883 ± 0.050 | 0.79 ± 0.16 | 0.89 ± 0.12 | +0.017 | 15 / 4 |
| simclr_resnet18 | 5nn | 30 | 0.886 ± 0.047 | 0.871 ± 0.054 | 0.83 ± 0.18 | 0.76 ± 0.15 | +0.008 | 11 / 10 |
| peak_profile_24 | logreg | 30 | 0.886 ± 0.052 | 0.873 ± 0.059 | 0.74 ± 0.18 | 0.87 ± 0.15 | +0.008 | 13 / 9 |
| simclr_resnet18 | logreg | 30 | 0.879 ± 0.058 | 0.864 ± 0.065 | 0.75 ± 0.15 | 0.79 ± 0.18 | +0.001 | 13 / 9 |
| simclr_resnet18 | 1nn | 30 | 0.877 ± 0.051 | 0.861 ± 0.061 | 0.78 ± 0.16 | 0.78 ± 0.14 | +0.000 | 0 / 0 |
| random_resnet18_init2 | 5nn | 30 | 0.869 ± 0.053 | 0.852 ± 0.064 | 0.73 ± 0.21 | 0.87 ± 0.15 | -0.008 | 9 / 14 |
| peak_profile_24 | 1nn | 30 | 0.868 ± 0.048 | 0.845 ± 0.058 | 0.72 ± 0.18 | 0.81 ± 0.15 | -0.010 | 7 / 11 |
| random_resnet18_init1 | 5nn | 30 | 0.863 ± 0.054 | 0.847 ± 0.063 | 0.78 ± 0.17 | 0.83 ± 0.17 | -0.014 | 7 / 13 |
| random_resnet18_init0 | 5nn | 30 | 0.854 ± 0.052 | 0.833 ± 0.063 | 0.73 ± 0.21 | 0.79 ± 0.18 | -0.024 | 5 / 14 |
| raw_pixels_64 | 5nn | 30 | 0.849 ± 0.051 | 0.829 ± 0.061 | 0.75 ± 0.20 | 0.77 ± 0.17 | -0.029 | 5 / 17 |
| peak_profile_24 | 5nn | 30 | 0.846 ± 0.039 | 0.823 ± 0.048 | 0.70 ± 0.19 | 0.72 ± 0.14 | -0.031 | 3 / 16 |

Per-class recall, family A, mean over the 30 splits (computed here from `frozen_paper_seeds/metrics.csv` + `frozen_extra_seeds/metrics.csv`):

| extractor | head | n splits | (1x1) | c(6x2) | (√13) | HTR |
|---|---|---|---|---|---|---|
| peak_profile_24 | 1nn | 30 | 1.000 | 0.950 | 0.729 | 0.720 |
| peak_profile_24 | 5nn | 30 | 0.988 | 0.917 | 0.710 | 0.700 |
| peak_profile_24 | logreg | 30 | 0.958 | 0.929 | 0.857 | 0.740 |
| random_resnet18_init0 | 1nn | 30 | 1.000 | 0.950 | 0.833 | 0.780 |
| random_resnet18_init0 | 5nn | 30 | 0.992 | 0.929 | 0.695 | 0.733 |
| random_resnet18_init0 | logreg | 30 | 0.992 | 0.925 | 0.814 | 0.833 |
| random_resnet18_init1 | 1nn | 30 | 1.000 | 0.933 | 0.800 | 0.793 |
| random_resnet18_init1 | 5nn | 30 | 0.988 | 0.929 | 0.705 | 0.780 |
| random_resnet18_init1 | logreg | 30 | 0.996 | 0.933 | 0.819 | 0.840 |
| random_resnet18_init2 | 1nn | 30 | 1.000 | 0.946 | 0.810 | 0.793 |
| random_resnet18_init2 | 5nn | 30 | 1.000 | 0.929 | 0.748 | 0.733 |
| random_resnet18_init2 | logreg | 30 | 1.000 | 0.933 | 0.829 | 0.760 |
| raw_pixels_64 | 1nn | 30 | 1.000 | 0.929 | 0.824 | 0.813 |
| raw_pixels_64 | 5nn | 30 | 1.000 | 0.925 | 0.662 | 0.747 |
| raw_pixels_64 | logreg | 30 | 0.971 | 0.925 | 0.848 | 0.900 |
| simclr_resnet18 | 1nn | 30 | 1.000 | 0.929 | 0.748 | 0.780 |
| simclr_resnet18 | 5nn | 30 | 0.988 | 0.929 | 0.757 | 0.833 |
| simclr_resnet18 | logreg | 30 | 0.975 | 0.929 | 0.800 | 0.753 |

Per-class recall of the fine-tuned models, 5 paper seeds (computed here from `finetune_paper_seeds/metrics.csv`): SimCLR fine-tune (1x1 0.975, c6x2 0.925, RT13 0.857, HTR 0.76; balanced accuracy 0.879); random fine-tune (0.975, 0.825, 0.743, 0.60; balanced accuracy 0.786).

README conclusions for family A (`README.md` "Results"), quoted: "Every runnable baseline lands between 0.81 and 0.91 accuracy (5 paper seeds): frozen SimCLR 1-NN 0.871 ± 0.041, raw pixels + logistic regression 0.886, random-weight ResNet-18 + 1-NN 0.886-0.900, fine-tuned SimCLR 0.893 ± 0.051, fine-tuned random-weight 0.807 ± 0.070"; "the 28-image test cannot rank these baselines"; "Over the 30 splits, raw pixels + logistic regression (0.914) is above SimCLR 1-NN (0.877) in 20 of 27 non-tied splits" (I recomputed: 20 better, 7 worse, 3 tied of 30, matching); "HTR ... recall 0.52-0.88 with sd up to 0.3"; "All of them are well above the fine-tuned Bradley-Terry reward model of §5.10 (0.4-0.7 on the same seeds' outer-test images) and consistent with the frozen-head result of §5.11 (0.73-0.86)". The README text also lists the protocol-check result: frozen SimCLR + 1-NN reproduces per seed 0.857, 0.857, 0.893, 0.821, 0.929 (mean 0.871 ± 0.041) (`test_simclr_1nn_reproduces_the_committed_paper_baseline`; seed order follows 42, 79, 123, 202, 303 and agrees with the paired entries I checked for seeds 202 = 0.821 and 303 = 0.929 in `frozen_paper_seeds/metrics.csv`).

### 1.8 How family A and family B relate (for the old/new separation)

- Same references (88, same per class) and a test set that is a superset: B-test = A-test + A-utility for the same seed (verified for seeds 202 and 303; for seed 202 the references are identical sets).
- Seed-level examples (SimCLR + 1-NN accuracy, seed 202 / 303): A 0.8214 / 0.9286 (28 images); B 0.8571 / 0.8750 (56 images). SimCLR + logreg: A 0.8571 / 0.8929; B 0.8750 / 0.9107. Raw pixels + logreg: A 0.8929 / 0.8571; B 0.8929 / 0.8750. (From the two `metrics.csv` folders.)
- Family A seeds 42, 79, 123 are the development seeds of the later study (`paper/results_overview.md:6`: "development seeds 42/79/123, not used in any comparison"); they are not in family B.
- Ranking differs between families because family A contains no ImageNet models; within the common models the ordering is similar: raw-pixel logreg, random-weight ResNet-18 heads and SimCLR heads are within ~0.03 of each other in both, with SimCLR 5-NN/1-NN at the lower end. Family A conclusion "pre-training is not visibly needed" is only partially supported by family B: ImageNet-pretrained features are about +0.056 above SimCLR logreg (paired, 28 of 32 seeds), while random-weight and raw-pixel features are not below SimCLR.

### 1.9 How the family-B and per-class numbers were computed

```python
import pandas as pd
R='code/active_learning_studies/classification_baselines/results/'
f=pd.read_csv(R+'relabeled_v18_frozen/metrics.csv'); t=pd.read_csv(R+'relabeled_v18_finetune_all/metrics.csv')
m=pd.concat([f,t])
for (e,h),g in m.groupby(['extractor','head']):
    g.accuracy.mean(), g.accuracy.std(ddof=1)          # also macro_f1, balanced_accuracy, HTR_recall, HTR_precision
    g['recall[(1 x 1)]'].mean()                          # per-class recall columns: recall[(1 x 1)], recall[c(6 x 2)], recall[(√13 x √13)], recall[HTR]
```
Paired differences: `s(e,h)=m[(m.extractor==e)&(m['head']==h)].set_index('seed').accuracy.sort_index(); d=s(A)-s(B); d.mean(), d.std(ddof=1), d.std(ddof=1)/32**.5`. Family-A per-class table uses the same grouping over the concatenation of `frozen_paper_seeds` and `frozen_extra_seeds`. Test-composition and subset checks used `predictions.csv` (columns `seed, extractor, head, image, truth, prediction`). All 1280 + 128 rows have no missing values (`isna().sum().sum() == 0` for the frozen file).

---

## 2. Image representation analysis (`code/active_learning_studies/image_representation_analysis/`)

Files: `study_description.md`; `generate_section5_representation_diagnostics.py` (139 lines; writes the `section5_diagnostics/` tables/figures from saved 2-D coordinates); `results/representation_exploration/` with `report.md`, `run_metadata.json`, `manifest.csv` (1278 rows: path, source, label, is_labeled), `cache/*.npy` (SimCLR and ImageNet features), `coordinates/*_pca.csv` and `*_tsne.csv` for raw pixels, SimCLR, ImageNet, `metrics/representation_metrics.csv`, `metrics/*_centroid_distance_matrix.csv`, `figures/*.png|pdf`, `section5_diagnostics/*`; and `results/selected_summaries/representation_exploration/` with `representation_analysis_notes.md` (identical text to `report.md`), `tables/representation_metrics.csv` (identical to `metrics/representation_metrics.csv`, checked by `diff`), and two t-SNE PNGs. The task description said `report.md` and `representation_analysis_notes.md`; they have the same content.

Question (`study_description.md`): do raw pixels, the shipped RHEED SimCLR encoder and ImageNet ResNet-18 organise the ideal reconstruction images differently, without using pairwise outcomes or active-selection results.

Population: 1,278 images = 154 labelled ideal images (five folders: `(1 x 1)` 41, `HTR` 29, `RT13` 38, `Twinned(2 x 1)` 4, `c(6 x 2)` 42) + 1,124 unlabelled trajectory images (`report.md`, `run_metadata.json`). NOTE: this analysis includes the 4 Twinned images and does NOT de-duplicate by content, unlike the classification baselines (144 images, four classes); it is therefore not the same population as Section 1.

Feature extraction (`run_metadata.json`): seed 42, device cuda. Raw pixels: grayscale, resize 224, flatten, /255 (50176-d). ImageNet ResNet-18: grayscale -> RGB repeat, official `ResNet18_Weights.IMAGENET1K_V1` transforms (512-d). RHEED SimCLR ResNet-18: grayscale -> RGB repeat, resize 224, Normalize(mean .5, std .25), checkpoint `classifier 2 context/simclr_resnet18_encoder.pth`, "encoder. prefix removed; projector. keys excluded", 120 / 120 tensors loaded (512-d). The recorded cache and checkpoint paths are Colab paths (`/content/quantum rheed codex/...`); the section-5 diagnostics `manifest.json` records Windows paths (`F:\intern\...`).

Full-space metrics (`results/representation_exploration/metrics/representation_metrics.csv` = `report.md` table). k = 5, cv_folds = 4, ideal images only (154):

| representation | 5-NN CV accuracy (4-fold) | silhouette (full) | silhouette (PCA 2-D) | Calinski-Harabasz (full) | CH (PCA 2-D) | mean within-class dist. | mean between-centroid dist. | PCA 2-D explained variance | within-class cosine dist. | between-centroid cosine dist. |
|---|---|---|---|---|---|---|---|---|---|---|
| raw_pixels | 0.831646423751687 | -0.13549396395683289 | -0.1728714108467102 | 7.848921298980713 | 8.006543159484863 | 343.1527404785156 | 355.9029541015625 | 0.9651384353637695 | nan | nan |
| imagenet_resnet18 | 0.8962550607287448 | 0.07059598714113235 | -0.05076570808887482 | 15.12442684173584 | 9.808753967285156 | 26.156583786010742 | 31.98275375366211 | 0.37446409463882446 | 0.3607039153575897 | 0.9049026370048523 |
| rheed_simclr_resnet18 | 0.8836032388663968 | 0.09214510023593903 | 0.027192046865820885 | 9.13625717163086 | 5.482640266418457 | 20.787593841552734 | 23.982431411743164 | 0.7617971897125244 | 0.3077555298805237 | 0.77425217628479 |

`study_description.md` "Observed result" rounds the 5-NN accuracies to 0.832 (raw), 0.884 (SimCLR), 0.896 (ImageNet). Its stated meaning: both learned encoders place same-class ideal images closer than raw pixels do; ImageNet's small advantage over SimCLR shows domain-specific pretraining is not automatically superior; no cause is identified; PCA/t-SNE "do not measure the pairwise Bradley-Terry objective and they do not establish an active-learning advantage". Research decision stated there: use the result as motivation to compare SimCLR and ImageNet under identical downstream partitions rather than to choose an encoder from a visualisation. `report.md` "Interpretation limits": t-SNE can exaggerate clusters; conclusions should use full-space metrics; "No pairwise labels or active-learning outcomes were used during feature extraction."

Centroid distance matrices (`metrics/*_centroid_distance_matrix.csv`, classes `(1 x 1)`, HTR, RT13, Twinned, c(6 x 2)), e.g. SimCLR: (1x1)-HTR 16.107, (1x1)-RT13 20.280, (1x1)-Twinned 35.511, (1x1)-c6x2 16.960, HTR-RT13 18.003, HTR-Twinned 37.096, HTR-c6x2 24.520, RT13-Twinned 23.889, RT13-c6x2 18.216, Twinned-c6x2 29.243. ImageNet: (1x1)-HTR 39.943, (1x1)-RT13 33.543, (1x1)-Twinned 37.420, (1x1)-c6x2 21.796, HTR-RT13 20.884, HTR-Twinned 37.322, HTR-c6x2 39.412, RT13-Twinned 24.403, RT13-c6x2 31.465, Twinned-c6x2 33.640. Raw pixels (different scale): (1x1)-HTR 588.647, (1x1)-RT13 331.550, (1x1)-Twinned 129.408, (1x1)-c6x2 73.365, HTR-RT13 267.190, HTR-Twinned 670.609, HTR-c6x2 638.989, RT13-Twinned 407.595, RT13-c6x2 378.081, Twinned-c6x2 73.597.

Section-5 diagnostics (`section5_diagnostics/`, computed on the saved 2-D PCA / t-SNE coordinates only; SimCLR and ImageNet only; `manifest.json`: k = 5, Euclidean distance in saved 2-D coordinates, "descriptive diagnostics only; not used for model selection"). Per-class 5-NN recall in 2-D (leave-one-out; `per_class_knn_metrics.csv`; support: 1x1 41, HTR 29, RT13 38, Twinned 4, c6x2 42):

| representation | projection | (1 x 1) | HTR | RT13 | Twinned | c(6 x 2) |
|---|---|---|---|---|---|---|
| SimCLR | PCA | 0.927 | 0.724 | 0.737 | 0.000 | 0.857 |
| SimCLR | t-SNE | 1.000 | 0.793 | 0.763 | 0.000 | 0.929 |
| ImageNet | PCA | 0.976 | 0.793 | 0.711 | 0.250 | 0.881 |
| ImageNet | t-SNE | 0.976 | 0.862 | 0.842 | 0.250 | 0.929 |

(rounded to 3 decimals from `per_class_knn_metrics.csv`). Overall 2-D leave-one-out 5-NN accuracy (computed here as trace / 154 of `knn_confusion_matrix.csv`): SimCLR PCA 0.7987, SimCLR t-SNE 0.8571, ImageNet PCA 0.8312, ImageNet t-SNE 0.8896. `trajectory_neighborhood_coverage.csv` (fraction of the 1,124 unlabelled trajectory images within a "near" threshold = 95th percentile of leave-one-out nearest-labelled-ideal distances in the 2-D projection): SimCLR PCA 0.7171 near / 0.2829 far (threshold 3.570); SimCLR t-SNE 0.5151 / 0.4849 (3.393); ImageNet PCA 0.8194 / 0.1806 (1.977); ImageNet t-SNE 0.4431 / 0.5569 (3.254). `class_separation_metrics.csv` holds a per-class separation ratio = median within-class / median nearest-other-class 2-D distance (e.g. SimCLR PCA: 1x1 0.460, HTR 0.128, RT13 0.139, Twinned 0.452, c6x2 1.144; ImageNet PCA: 1.075, 0.208, 0.181, 0.489, 0.294; full list in the CSV). Figures: `figures/{raw_pixels,imagenet_resnet18,rheed_simclr_resnet18}_{pca,tsne}.{png,pdf}`, `section5_diagnostics/*.png`.

Status: complete (descriptive, exploratory). Use caution: this is the only place where numbers 0.832 / 0.884 / 0.896 come from; they are 4-fold CV on 154 images incl. Twinned, not the 88/56 split.

---

## 3. Simulator-augmented Classifier2 (`code/active_learning_studies/simulator_augmented_classifier2_preliminary/`)

STATUS: protocol and code only; NO results exist. `README.md` ("Current research decision"): "No arm has been run to completion in the committed evidence. The next step is the preflight audit followed by the three-arm paired comparison." `study_description.md` ("Current status"): "No performance result is currently committed." I found no result JSON in the folder or elsewhere in the repo (`find` for simulator JSON returns only `fixed_protocol.json`).

Files: `README.md`, `study_description.md`, `fixed_protocol.json`, `simulator_study_common.py` (341 lines), `validate_p656_synthetic_archive.py`, `build_strict_real_image_partitions.py`, `audit_real_pairwise_image_capacity.py`, `run_resumable_one_t4_simulator_pretraining_queue.py` (158 lines; 15-cell queue), `aggregate_paired_simulator_preliminary_results.py`, `create_real_and_synthetic_contact_sheet.py`, `run_simulator_study_behavior_tests.py`; test: `code/active_learning_program/code_behavior_tests/test_simulator_augmented_classifier2_preliminary.py`.

Question: do labels from the RHEED simulator improve a Classifier2-compatible model on real held-out images (transfer, not synthetic accuracy)?

Data contract: archive `classifier-sto-v6-dual-raster__p656_aligned_peak.zip` (not in the repository), 2,250 PNGs of 656x492: 3 views x 250 latent surfaces x 3 supported classes (`Twinned(2 x 1)`, `c(6 x 2)`, root-13); every image marked `synthetic_training_only`; partitioned by `same_surface_group`, never by PNG. The simulator has no `(1 x 1)` or `HTR` labels, so the real outer test is three-class and "cannot be numerically pooled with historical five-class Classifier2 results". NOTE: this three-class test includes `Twinned(2 x 1)`, which the main project excludes (the real Twinned count is tiny; `fixed_protocol.json` lists `real_evaluation_types`: Twinned, c(6 x 2), (√13 x √13)).

Arms (all 5 paired seeds 42, 79, 123, 202, 303; shipped SimCLR initialisation; 5-output reward head):
1. real-only baseline (real pairwise + ideal + Bad training only);
2. synthetic-only transfer diagnostic (synthetic supervised pre-training only; measures simulator-to-real gap);
3. synthetic pre-train then real fine-tune.

Fixed protocol (`fixed_protocol.json`): `real_partition_seed` 20260817; real training: 30 epochs, 500 samples per epoch, batch 16, lr 1e-4, weight decay 1e-4; synthetic pre-training: 10 epochs, batch 32, lr 1e-4, weight decay 1e-4, synthetic validation fraction 0.15. Safeguards: synthetic images never enter real validation/outer-test metrics; all views of a `same_surface_group` stay in one partition; real train/validation/outer-test image IDs mutually exclusive; five-class historical result not pooled. Real split builder (`simulator_study_common.py:156-190`): per supported class, hash-deduplicated images are shuffled with `random.Random(20260817)`; validation = max(1, round(0.2 n)), test = max(1, round(0.2 n)), rest train; non-evaluated classes ((1 x 1), HTR) go entirely to train; fails if fewer than four unique hashes or fewer than two training anchors.
Model (`simulator_study_common.py:242-256`): ResNet-18 children[:-1] with the shipped SimCLR checkpoint + head `Linear(512,256) - ReLU - Dropout(0.1) - Linear(256,5)`. Synthetic loss: cross-entropy over the three supported output dimensions only (`README.md`). Real-stage objective: same as Classifier2 (pairwise BT / tie / not-apply losses, `simulator_study_common.py:292-297`) with per-batch source mix 0.60 pairwise / 0.25 ideal-vs-trajectory / 0.15 Bad (`:277-285`).
Outputs per seed: JSON with real outer-test accuracy, per-class metrics, confusion, provenance. Aggregation: raw per-seed values, paired (transfer minus real-only) differences, bootstrap intervals, figures. Claim criterion: transfer must show a consistent paired advantage on the untouched real outer test. Queue: 15 cells (5 seeds x 3 arms), one checkpoint per epoch, atomic final JSON, resumable.

---

## 4. Process-metadata fusion (`code/active_learning_studies/process_metadata_fusion_for_rheed_prediction/`)

STATUS: registered architecture and data-interface scaffold; NO performance experiment has run and none is possible with the supplied data. `fixed_process_metadata_fusion_settings.json`: `"status": "registered architecture and data-interface scaffold; no performance experiment has run"`. `study_description.md`: "It is **not** a completed performance study and contributes no metadata performance claim to the technical report." No raw ZIP, image, mapping, checkpoint or result is in the repository (`find -name "*.zip"` returns nothing; `data/metadata/process_metadata_template.csv` only has a header `image_path,temperature,pressure,elapsed_time,exposure_ms,beam_energy`).

Question: do routine process-monitor values (available no later than a RHEED frame) improve RHEED reconstruction classification/reward prediction beyond the image alone? Active-selection effects would be a separate later phase.

Observed data: one growth-session bundle `AI_AJ002_STO_20260805_165051.zip` (179 KB, no images): 198 sensor rows (~10 s spacing), 132 heartbeat frame references (laboratory Windows paths), 0 future sensor matches, 132 unresolved image references (no image bytes, no mapping table). It passes schema and causal alignment checks but cannot support any split.

Features (16 inputs): 8 numeric - `elapsed_s`, `pyrometer_temp_C`, `mistral_v_actual_V`, `mistral_i_actual_A`, `chamber_pressure_mbar`, and backward-looking rates of temperature, voltage and current (rate from a sensor row and its immediately preceding row; first rate missing) - each with a missingness flag. Causal alignment: backward `merge_asof`, latest sensor row at or before the frame timestamp. Median imputation and standardisation fitted on training sessions only.
Excluded inputs: `recon_*`, `classifier_recon_*`, `classifier_status`, `grower_corrected`, `live_labels.csv`, notes/free text, auto-capture states, change scores, set-change events.
Models (`process_metadata_fusion_models.py:build_registered_reward_model`): image-only = `BTModel(metadata_dim=0)` (shipped SimCLR + 5-output head); metadata-only = `MetadataOnlyBradleyTerryRewardModel` (16 -> 64 -> 64 MLP with ReLU, then `Linear(64,512)+ReLU`, then the reward head; `process_metadata_fusion_core.py:248-261`); late fusion = `BTModel(metadata_dim=16)` (`code/active_learning_program/pairwise_active_learning_pipeline.py:110-148`): 512-d SimCLR image embedding concatenated with the metadata branch output (16 -> 64 -> 64, ReLU), `fusion = Linear(576, 512) + ReLU`, then the unchanged reward head `Linear(512,256) - ReLU - Dropout(0.2) - Linear(256,5)` (dropout default 0.2 in `BTModel`). The code agrees with the written description.
Split policy: each session ZIP is one run; complete-run-disjoint and image-disjoint train/validation/outer-test. Code refuses to run with fewer than 3 image-resolved sessions; requested target >= 12 independent sessions. Claim criterion: stable fusion advantage on the untouched run-disjoint outer test; then, separately, active-learning comparison.
Files: `README.md`, `study_description.md`, `fixed_process_metadata_fusion_settings.json`, `process_metadata_fusion_core.py` (261 lines), `process_metadata_fusion_models.py`, `build_causally_aligned_process_metadata_manifest.py`, `validate_growth_session_metadata_bundles.py`, `verify_run_disjoint_metadata_experiment_capacity.py`; test `test_process_metadata_fusion_session_bundles.py`. Literature cited in `study_description.md`: Du et al. 2024 (TIP, arXiv 2407.07582), Wolf et al. 2022 (DAFT), Salvi et al. 2024.

---

## 5. RHEED trajectory-ordering analysis (`code/active_learning_studies/rheed_trajectory_ordering_analysis/`)

Two stages (`study_description.md`):
1. COMPLETED: a filename/order audit of the 1,124 trajectory frames (`results/temporal_constraint_audit/`). It extracts trajectory ID, leading filename index, frame token and temperature token; reports missing/duplicate indices and parsing ambiguity. Result (`trajectory_order_summary.csv`, `temporal_audit_manifest.json`):

| trajectory | frames | parsed | unparsed | duplicate indices | missing indices | first frame | last frame | order ambiguous |
|---|---|---|---|---|---|---|---|---|
| 2022-02-04/RR220204A | 388 | 388 | 0 | 0 | 0 | 2022-02-04/001_RR220204A_933C_0006.bmp | 2022-02-04/388_RR220204A_934C_2355.bmp | False |
| 2022-02-06/RR220206A | 287 | 287 | 0 | 0 | 0 | 2022-02-06/001_RR220206A_165C_1659.bmp | 2022-02-06/287_RR220206A_165C_2303.bmp | False |
| 2022-04-11/RR220411A | 449 | 449 | 0 | 0 | 0 | 2022-04-11/001_RR220411A_180C_1417-01.bmp | 2022-04-11/449_RR220411A_278C_2010.bmp | False |

Total 1,124 frames, 3 trajectories (matches `frame_count` 1124, `trajectory_count` 3 in the manifest and the Classifier2 docs' per-folder counts 388 / 287 / 449). `trajectory_frame_manifest.csv` has 1,124 rows. Meaning: a numeric filename index gives an ordering observation, not a physical transition.
Audit report states (`temporal_audit_report.md`): it is "a descriptive filename/order audit, not a temporal classifier experiment"; the three physics statements (HTR comes last; trajectory starts at 1x1; 1x1 may pass through bad before another type) are tentative, `enabled: false`, "not converted into labels, a loss, a decoding rule, or a selection constraint"; `prediction_scoring_completed: false` because no saved validated downstream classifier checkpoint exists and the current classifier setup "has no validated `bad` state detector". `data/temporal_constraints.json` (sha256 `61975bfb...ac2d4906eb3915fcfbe5ba578be901e835acc28`) holds the tentative rules.
2. IMPLEMENTED, NOT RUN: a soft Viterbi decoder (`code/active_learning_program/decode_rheed_trajectory_with_higher_order_constraints.py`; configuration `higher_order_trajectory_constraint_configuration.json`; test `test_higher_order_trajectory_constraint_decoder.py`) for externally supplied six-state frame probabilities (`(1 x 1)`, `Bad`, `Twinned(2 x 1)`, `c(6 x 2)`, `(√13 x √13)`, `HTR`). Three soft penalty rules, each base log-penalty 1.0: `initial_state_not_1x1`; `skip_bad_before_other_reconstruction`; `leave_htr`. Sensitivity multipliers: weak 0.223143551 (evidence factor 1.25), moderate 0.693147181 (2.0), strong 1.609437912 (5.0). Safeguards: calibrated probability table required and not silently rescaled; no rule is hard; raw framewise argmax, three decoded paths and change flags always retained; "a trajectory-level decoding prior, not a metadata feature and not a training loss".
Status: no decoded result exists ("no saved calibrated downstream six-state classifier probability table that includes a validated `Bad` state ... there is no decoded trajectory result to interpret yet"). Needed input: table with trajectory ID, ordered frame ID, six calibrated class probabilities. Also in the folder: `higher_order_trajectory_constraint_literature_review.md` (832 words; motivation, Kajdos & Stemmer 2014, oxygen-vacancy literature; design rationale for soft constraints). Complementary to process-metadata fusion; not to be merged with pair-disjoint AL curves.

---

## 6. Justin Meng's Classifier2 reference recipe (`code/classifier2/`)

Provenance and files: `README.md` (972 words, design memo "as of 2025-12-14"), `TECHNICAL_REPORT.md` (1,623 words, "Report generated: December 2024", `TECHNICAL_REPORT.md:360`), `IMPLEMENTATION_GUIDE.md` (2,008 words, "v2.1", "Document updated: January 2025", `IMPLEMENTATION_GUIDE.md:424`), `research_discussion_notes.docx` (30,489 bytes; NOT read - name only), `pretraining_source_notes/UPSTREAM_SOURCE.md`, `simclr_encoder_checkpoint/simclr_resnet18_encoder.pth`, `classifier_training_code/` (`train_unified.py` 698 lines, `bradley_terry_model.py` 439, `evaluate.py` 773, `learning_curve.py` 331, `train_fraction.py` 31, `preprocess_images.py` 263, `analyze_data.py` 255, `fetch_pairwise_data.py` 186, `legacy_paths.py` 17). Upstream: `https://github.com/ymeng3/Quantum`, pinned commit `bc19e167586da25ac314b5aa7c116e8d48141723` (audit 2026-08-09; `UPSTREAM_SOURCE.md`). `code/README.md` calls `classifier2/` "PhD-authored reference code ... read-only historical reference". `git log -3 -- code/classifier2` returns one commit, `931a0ced4` (2026-10-08, "Report §5.14: sensitivity to the recalibrated head schedule").

### 6.1 Architecture

- Encoder: torchvision ResNet-18 with `pretrained=False`, final FC removed (`children()[:-1]`, output 512-d after global average pooling), initialised from the SimCLR checkpoint via `load_state_dict` (`train_unified.py:289-298`; `bradley_terry_model.py:46-55`). Input 224 x 224, grayscale converted to 3 channels (`train_unified.py:93,100`).
- Reward head: `Linear(512, 256) -> ReLU -> Dropout(0.1) -> Linear(256, 5)` (`train_unified.py:300-306`; `TECHNICAL_REPORT.md:71-76`; `IMPLEMENTATION_GUIDE.md:29`). Five outputs = one reward per type, order `[(1 x 1), Twinned(2 x 1), c(6 x 2), (√13 x √13), HTR]` (`train_unified.py:63-69`). `TECHNICAL_REPORT.md:91`: ~11.2M parameters. `IMPLEMENTATION_GUIDE.md:386-387`: encoder ~11M, reward head ~130K.
- Whole model fine-tuned end to end (encoder not frozen) (`train_unified.py:472`: `optim.AdamW(model.parameters(), ...)`; `IMPLEMENTATION_GUIDE.md:386`: "fine-tuned").
- `README.md` (design memo) says instead "The model outputs 6 scores per image" with a sixth "Quality" output (`README.md:189-198`) and a `classify_image.py` (`README.md:208`) that does not exist in the folder; `TECHNICAL_REPORT.md` and the code use 5 outputs; the "Bad" class and quality score are produced at inference by win-rate comparison to reference scores (`IMPLEMENTATION_GUIDE.md:197-251`).

### 6.2 Data sources and per-batch sampling (`train_unified.py:153-167`)

`__getitem__` draws `r = random.random()`: `r < 0.60` -> pairwise sample; `0.60 <= r < 0.85` -> ideal-anchor sample; else -> bad-image sample (with fallbacks when a source is empty). Documented identically: `TECHNICAL_REPORT.md:128-134` (60% / 25% / 15%), `IMPLEMENTATION_GUIDE.md:61,88,107`.
- Pairwise (`:169-201`): row drawn uniformly from the valid training rows (types in the 5-type list, winner in `{'1','2','tie','not_apply'}`); 50% random swap of image order (winner flipped for 1/2) (`:183-189`); confidence weight from `CONFIDENCE_MAP`: `Confident` 1.0, `Somewhat sure` 0.7, empty/None 1.0 (`:77-82`; documented as "v2.0", `IMPLEMENTATION_GUIDE.md:116-123`).
- Ideal anchoring (`:203-249`): choose a type uniformly among types that have ideal images (`:210`; not proportional to class size), pick an ideal image of that type; with probability 0.7 pair it with a random trajectory image, with probability 0.3 with an ideal image of another type (`:215-225`); the ideal image wins on the type's dimension, order randomised 50/50 (`:232-249`), weight 1.0.
- Bad images (`:251-280`): a Bad image vs a random trajectory image, type index drawn uniformly from the 5 types (`:261`), the trajectory image wins, order randomised, weight 1.0. Bad images are the rows of the absolute-scoring CSV whose `Reconstruction` contains "Bad" (`:403`).
- Data counts documented in three different states: README (as of 2025-12-14): 235 pairwise comparisons, 90 unique pairs, 159 unique images, 13 bad images, 40 ideal images (HTR 19, RT13 21) (`README.md:12-31`); TECHNICAL_REPORT (Dec 2024): the same 235 / 90 / 159 / 19 / 21 / 13 (`TECHNICAL_REPORT.md:7-15`); IMPLEMENTATION_GUIDE v2.1 / `train_unified.py` docstring (Jan 2025): 678 comparisons, 179 pairs, 18 bad images, ideal HTR 21, RT13 21, 1x1 27, c6x2 24, Twinned 6, total 99 (`IMPLEMENTATION_GUIDE.md:63,92-98,109,328,340`; `train_unified.py:11-19`). Current repository data: 154 ideal files (Section 1.2). These three snapshots are not reconciled in the repo.
- Trajectory images: 1,124 from folders `2022-02-04` (388), `2022-02-06` (287), `2022-04-11` (449) (`TECHNICAL_REPORT.md:17-24`; `train_unified.py:426`); used as the "random trajectory" opponent pool.

### 6.3 Losses (`train_unified.py:313-355`; `TECHNICAL_REPORT.md:106-124`; `IMPLEMENTATION_GUIDE.md:129-146`)

For the type index of the sample, r1 and r2 are the 5-output rewards of image 1 and image 2 at that type:
- winner = image 1: `-logsigmoid(r1 - r2)`; winner = image 2: `-logsigmoid(r2 - r1)` (so P(A beats B) = sigmoid(r(A) - r(B)));
- tie: `|r1 - r2|` (no margin; `:346`);
- not_apply: `ReLU(r1) + ReLU(r2)` (`:352`);
- each per-sample loss multiplied by the confidence weight; the four groups are averaged within the group and re-weighted by the group's share of the batch (`l.mean() * mask.sum() / batch_size`, `:335,341,347,353`).
Dimensions are learned independently; no cross-dimension signal except the ideal-vs-other-type pairs (`IMPLEMENTATION_GUIDE.md:154-163`).
DISCREPANCY: `classifier_training_code/bradley_terry_model.py:145-177` (an earlier module) defines tie loss as `ReLU(|r1 - r2| - 0.1)` and not-apply as `ReLU(r - (-1.0))` for both images; `train_unified.py` (and the documents) use the unmargined forms above. The documented/used recipe is that of `train_unified.py`.

### 6.4 Optimisation (`train_unified.py:436,472-473,492,695`)

| hyper-parameter | value | pointer |
|---|---|---|
| epochs | 30 | `train_unified.py:436,695`; `TECHNICAL_REPORT.md:144`; `IMPLEMENTATION_GUIDE.md:401` |
| samples per epoch | 500 (dataset length) | `train_unified.py:113,436,695`; `IMPLEMENTATION_GUIDE.md:404` |
| batch size | 16 | `train_unified.py:436,695` |
| optimiser | AdamW | `train_unified.py:472` |
| learning rate | 1e-4 | `train_unified.py:436,695` |
| weight decay | 1e-4 | `train_unified.py:472` |
| LR schedule | CosineAnnealingLR, `T_max = epochs` (stepped per epoch) | `train_unified.py:473,498` |
| gradient clipping | `clip_grad_norm_(max_norm=1.0)` | `train_unified.py:492` |
| DataLoader | `shuffle=True`, `num_workers=0` | `train_unified.py:455` |
| device | CUDA if available | `train_unified.py:443` |
| checkpoint | `best_model.pth` saved whenever the epoch's mean TRAINING loss is a new best; `final_model.pth` at the end; `test_model()` loads `best_model.pth` | `train_unified.py:501-506,515-517,621` |
| pairwise hold-out | 20% of unique image pairs (`pair_key` = sorted pair of paths), `random.seed(42)`, shuffled, first 80% train; all comparisons of a pair stay together | `train_unified.py:358-391`; `TECHNICAL_REPORT.md:28-35` (72 train pairs / 185 comparisons; 18 test pairs / 48 comparisons) |
| seed | 42 default for the split; no global torch seed set in `train_unified.py` | `:358` |
| dropout | 0.1 in the head | `:304` |
| encoder BatchNorm | trainable in train mode (no freezing code) | `:289-292` |

Learning-curve variant (`learning_curve.py`): same model/loss; `samples_per_epoch=300` (`learning_curve.py:160`, differs from 500), epochs 30, batch 16, lr 1e-4, AdamW wd 1e-4, cosine `T_max=epochs` (`:159,187-188`); fractions {0.2, 0.4, 0.6, 0.8, 1.0} with 2 runs per fraction (`:326-330`; function default is 0.1...1.0 with 3 runs, `:230-240`), seeds 42 + run (`:260`). `train_fraction.py`: CLI fraction, `--seed 42`, `--epochs 30`.

### 6.5 Augmentation and preprocessing (`train_unified.py:85-102`; `TECHNICAL_REPORT.md:93-98`)

- Training transform: `Resize((224,224))`, `RandomAffine(degrees=5, translate=(0.05,0.05), scale=(0.95,1.05))`, `ColorJitter(brightness=0.2, contrast=0.2)`, `ToTensor`, grayscale->3 channels, `Normalize(mean=[.5,.5,.5], std=[.25,.25,.25])`. Evaluation transform: same without affine/jitter. (`TECHNICAL_REPORT.md:98` documents only "random affine (±5° rotation, ±5% translation), color jitter"; the scale range 0.95-1.05 and jitter strengths appear only in the code.)
- Pair-order flip (50%) as augmentation (`README.md:180-186` mentions rotation, brightness, contrast, blur; the code has no blur).
- Images are opened with PIL and converted to `'L'` (grayscale) before the transform (`train_unified.py:150`). `IMPLEMENTATION_GUIDE.md:49-55` explains grayscale: "RHEED images are often captured with a green tint (phosphor screen artifact)", colour is noise, the SimCLR encoder was pre-trained on grayscale.
- Optional pre-processing script `preprocess_images.py` (modifies trajectory images with backup): docstring says "Apply 350% brightness to all BMP images (like labeling software)" (`:6`), `apply_brightness(img, factor=3.5)` (`:79`), but `preprocess_all_images(brightness_factor=1.5)` and CLI `--brightness` default 1.5 ("150%") apply 1.5 and "Only applies brightness to TRAJECTORY images" (`:116-130`; CLI default `:252`). It also converts 2025 grayscale images to a green-phosphor format (`:7, 25-76`). UNCLEAR: whether the trajectory images currently in `data/original data/Trajectories` were pre-processed.

### 6.6 SimCLR pre-training as documented

- What the documents say: the encoder is "pretrained with SimCLR on RHEED images" / "on unlabeled RHEED images", taken from "Classifier1" (`TECHNICAL_REPORT.md:63,87`; `README.md:141-144`: "Use SimCLR encoder from Classifier1/artifacts/encoders/ ... Already trained on RHEED domain"; `IMPLEMENTATION_GUIDE.md:23,54,389`).
- What is NOT documented anywhere in the repo: the SimCLR training recipe (augmentations, temperature, projection head, batch size, epochs, optimiser, dataset). `pretraining_source_notes/UPSTREAM_SOURCE.md`: the audited upstream commit contains the checkpoint at `Classifier1/artifacts/encoders/simclr_resnet18_encoder.pth` and the downstream scripts `Classifier2/train_unified.py`, `train_fraction.py`, `train_v5.7.py`, but "No executable SimCLR/self-supervised pretraining entry point or its local dependencies are present in that commit"; no source is vendored; "This audit must not be treated as proof that the upstream checkpoint produced the local shipped checkpoint." Local check: the shipped checkpoint has 120 tensor keys beginning `0.weight`, `1.weight`, ... matching `nn.Sequential(*list(resnet18.children())[:-1])`. An earlier repo document (`code/active_learning_studies/pair_disjoint_not_image_disjoint/results/earlier_explorations/legacy_documentation/TECHNICAL_REPORT_before_professor_audit.md`) says "no SimCLR pretraining routine was found, so its recipe is not inferred."
- Preprocessing the checkpoint is used with downstream: grayscale, 224x224, mean 0.5 / std 0.25 (the `Normalize` above).
- Checkpoint-loading subtlety: `train_unified.py:298` loads the state dict directly into the Sequential encoder (strict), the baseline/active-learning code strips an `encoder.` prefix and drops `projector.` keys (`baseline_features.py:60-65`, `representation run_metadata.json`: "encoder. prefix removed; projector. keys excluded", 120 / 120 tensors).
- `research_discussion_notes.docx` (30,489 bytes, in `code/classifier2/`) exists and may contain additional notes; I did not open it.

### 6.7 Inference and evaluation as documented

- Win-rate inference (`IMPLEMENTATION_GUIDE.md:167-251`; `evaluate.py:110-234`): per-dimension rewards are not comparable across dimensions (argmax rejected, `:156-163`); `WinRate_T(x) = (1/N) sum_i sigmoid(r_T(x) - r_T(ref_i))` (sigmoid then mean). Classification: for each type T compare x to all reference images of OTHER types on dimension T; predicted class = argmax of these win-rates. Quality = same-type win-rate. Bad detection: mean over dimensions of `(1/N_bad) sum sigmoid(r_T(bad_ref_i) - r_T(x))` > threshold 0.6 -> "Bad" (`evaluate.py:130, 175`; `IMPLEMENTATION_GUIDE.md:214`).
- Pairwise-holdout "accuracy" in `train_unified.py:528-607` counts: winner 1/2 correct if the rewards order correctly; tie correct if `|r1 - r2| < 0.5` (`:574`); not_apply correct if both rewards < 0 (`:577`). `bradley_terry_model.py:371-406` instead counts only decisive (1/2) rows.

### 6.8 Documented results (quote only; numbers from the three documents disagree)

| quantity | value | source |
|---|---|---|
| Single-image accuracy, Test folder | 71.4% (5/7) | `TECHNICAL_REPORT.md:221-223` |
| Single-image accuracy, Val folder | 60.0% (3/5) | `TECHNICAL_REPORT.md:224` |
| Single-image accuracy, combined | 66.7% (8/12) | `TECHNICAL_REPORT.md:225,345` |
| Pairwise hold-out accuracy | 71.4% on 28 decisive comparisons of 18 test pairs; per type: (1x1) 3/7, Twinned 1/3, c(6x2) 2/4, (√13) 10/10, HTR 4/4 | `TECHNICAL_REPORT.md:241-255` |
| Learning curve (hold-out 18 pairs, 48 comparisons) | 20%: 68.8% (14 pairs/32 comp.); 40%: 75.0% (28/67); 60%: 75.0% (43/100); 80%: 81.2% (57/140); 100%: 83.3% (72/185) | `TECHNICAL_REPORT.md:284-292` |
| 4-class ideal split (80/20 reference/test, Twinned excluded) | overall 82.4% (14/17): HTR 4/4, c(6x2) 4/4, (1x1) 4/5, (√13) 2/4 | `IMPLEMENTATION_GUIDE.md:346-358` |
| Pairwise hold-out (v2.1) | "Overall pairwise accuracy 90.6%" | `IMPLEMENTATION_GUIDE.md:360-364` |
| Baselines in v2.1 doc | SimCLR + prototype (Classifier1 approach) 41.2%; SimCLR + win-rate without pairwise training 35.3%; Classifier2 82.4% ("approximately doubles") | `IMPLEMENTATION_GUIDE.md:366-376` |

Discrepancies to be aware of: pairwise hold-out accuracy is 71.4% (28 decisive, `TECHNICAL_REPORT.md:243`) in the same report that gives 83.3% for the 100% learning-curve point on 48 comparisons (`:292`) and 90.6% in the v2.1 guide on a different data version; the definitions of "correct" differ (Section 6.7). `TECHNICAL_REPORT.md` is dated December 2024 while `README.md` says data "as of 2025-12-14" and the guide January 2025 (probable year typo; not resolvable from the repo: UNCLEAR). `paper/completion_report.md:33` (row 17) describes this reference as "positive results are a data-fraction learning curve (1 seed, 18 test pairs) and 'pairwise training beats the prototype baseline' (41% vs 82%) ... Our prototype head: 0.541 (his 41%), our reward model 0.86-0.89 (his 82% on 17 images)"; the 0.541 is the `simclr_resnet18` + `prototype` row of Section 1.6 (0.541 ± 0.089).

---

## 7. Remaining directories / items (one line each)

| Path | What it is |
|---|---|
| `code/active_learning_program/code_behavior_tests/` | 24 pytest files (list: `test_advanced_features`, `test_budget_curve_manifest_filters`, `test_classification_baselines`, `test_dataset_protocol`, `test_endpoint_extensions`, `test_explore_pca_tsne`, `test_fixed_epoch_single_shot_comparison`, `test_fixed_protocol_validation`, `test_frozen_encoder_order_invariance`, `test_graph_strategies`, `test_higher_order_trajectory_constraint_decoder`, `test_judgment_unit`, `test_label_free_inputs`, `test_mc_dropout_uncertainty`, `test_new_methods`, `test_new_pair_strategies`, `test_process_metadata_fusion_session_bundles`, `test_project_paths`, `test_protocol_diagnostics`, `test_selection_benchmark`, `test_simulator_augmented_classifier2_preliminary`, `test_technical_report_audit`, `test_temporal_constraint_audit`; plus `__pycache__`); about 1,681 lines in total. Not run by me. |
| `code/active_learning_program/` (other) | Reusable BT model, data loading, acquisition methods, launchers (`pairwise_active_learning_pipeline.py`, `pair_acquisition_methods.py`, `monte_carlo_dropout_uncertainty.py`, `synthetic_bt_benchmark.py`, `decode_rheed_trajectory_with_higher_order_constraints.py`, ...). Source code, not a result claim. |
| `paper_replicate/` | Adaptation of the PS-Transformer "peak-aware" idea to static STO images: ResNet-18 (frozen laboratory SimCLR) embedding + 24-d peak-profile features -> BT reward model; code (`peak_aware_static_rheed_reward_model.py`, `train_peak_aware_reconstruction_reward_model.py`, `evaluate_image_disjoint_reconstruction_reward_model.py`, `run_five_fold_unseen_image_reward_classifier_study.py`, ...), `tests/`, `COLAB_EXECUTION_COMMANDS.md`, `README.md` and `results/` (26 small files). `README.md` states "No five-fold classifier result has been published yet." Existing results: `results/static_peak_aware_reward_model_seed_042_to_303/` - image-encoder-only vs encoder+peak-feature validation comparison: seed 42: 0.6875 vs 0.6875, seed 79: 0.875 vs 0.8125 validation pairwise-winner accuracy (16 decisive validation pairs; 241 training pairs; 172 direct-label anchors; 12 epochs); selected variant `image_encoder_only`; sealed image-disjoint test: 8 pairs, 5 decisive, winner accuracy 1.0 (5/5 decisive; `sealed_test_pairwise_evaluation.json`); only `seed_042` and `seed_079` sub-folders exist although the folder name says 042 to 303. `results/session_held_out_static_rheed_classifier_t4/protocol/session_held_out_data_readiness_audit.json`: session-held-out protocol requires >= 50 decisive pairs per outer fold; folds 2022-02-04 (16 decisive of 97 pairs), 2022-02-06 (13 of 27), 2022-04-11 (31 of 118); the first two folds are marked `eligible: false` (the third fold's flag was not read). These are earlier-protocol records, not part of the headline study. |
| `code/active_learning_studies/pair_disjoint_not_image_disjoint/paper_assets/` | Nine figures (2.0 MB) for the earlier `code/ACADEMIC_REPORT_DRAFT.md`: `eight_strategy_outer_test_accuracy_curve.png`, `endpoint_gain_over_random.png` (made by `plot_endpoint_forest.py`), `historical_encoder_screen.png`, `historical_selector_budget_curve.png`, `historical_symmetry_factorial.png`, `leakage_safe_split_protocol.svg`, `pipeline_and_evaluation_protocol.svg` (these five by `generate_academic_report_assets.py`), `paired_outer_test_difference_vs_random.png`, `seed_level_outer_test_scatter.png` (made by `generate_simclr_identity_safe_task3_figures.py`, written to its own destination; origin of these two in `paper_assets/` UNCLEAR). Files dated 2026-12-20, i.e. figures of the older v1.8, 28-image-test studies, not of the relabeled headline study. I did not open the images. |
| `code/active_learning_studies/pair_disjoint_not_image_disjoint/` | The main active-learning study folder (pair-disjoint curves, frozen-encoder strategies, judgment-unit studies, new-method preregistrations 1-7, graph exploration, `analyze_relabeled.py`, `relabeled_main_study.py`, 584 MB with results). Covered by other report parts. |
| `code/justin_classifier2_reproduction/` | Reproduction of Justin's Classifier2 recipe, frozen adapter, AL studies, `UNIFIED_REPORT.md`, `COMPLETION_REPORT.md`, `report_parts/` (125 MB). Other part. |
| `code/ACADEMIC_REPORT_DRAFT.md`, `code/TECHNICAL_REPORT.md`, `code/README.md` | Long report draft (26,902 words; §5.19 is the classification-controls section, lines 1202-1235 and 1266), technical report (1,897 words) and evidence map. Note: the draft §5.19 reports family A only (28-image test). |
| `paper/` | `results_overview.md`, `completion_report.md`, `experiment_protocol.md`, `method_section.md`, `data_notes.md`, `related_work.md`, `relabeled_v18_confirmation_preregistration.md`, `old_significant_strategies_plan.md` (96 KB). Contain the headline (family B) summaries. Other part. |
| `data/` | `original data/` (ideal-image folders STO_ideal_1x1/HTR/RT13/Twinned2x1/c6x2, `Trajectories/` of 1,124 BMPs in three dates, CSV exports incl. `Quantum Label Data - Pairwise_Comparisonv1.8-relabeled.csv`, `...v1.8.csv`, `...Absolute_Scoringv1.8 (1).csv`), `metadata/process_metadata_template.csv` (header only), `temporal_constraints.json`. 403 MB. |
| `colab/` | `copy_seed202_task3c.ipynb`, `copy_task3c_cells_from_drive.py`, `run_experiments_colab.ipynb` (24 KB). Colab helpers. |
| `logs/` | 81 log files (732 KB), e.g. `chain1.log`, `confirm*_A/B.log`, `dev_*.log`; run logs of the relabeled/dev/confirmation studies. |
| `NEW_METHODS_LOG.md`, `TODO_PROMPTS_FOR_REVIEW.md`, `pseudo code.md`, root `README.md` | Overnight log of the new-acquisition-methods branch (2026-10-09; development seeds 600-629, confirmation 700-734); a Chinese-language to-do prompt list for the four commitments to the professor (baselines first); Algorithm 1 pseudo-code for BT training; repository overview. |
| `code/active_learning_studies/classification_baselines/__pycache__/` | Compiled files, includes `run_baselines.cpython-313.pyc` etc.; irrelevant. |

---

## 8. Status table and inconsistencies

| Item | Status | Notes |
|---|---|---|
| Classification baselines, family A (v1.8 default, 28 test, 5 + 25 splits) | complete; superseded as headline by family B | README and tables only cover this; ImageNet rows missing there |
| Classification baselines, family B (relabeled, 88/56, 32 discovery seeds; frozen 10 extractors x 4 heads; fine-tuning ResNet-18 x {ImageNet, random, SimCLR} + ViT-B/16 ImageNet) | complete (32/32/32/32 seeds) | not described in the baselines README; documented in `paper/results_overview.md` and `paper/completion_report.md` (item 8) |
| Baselines on confirmation seeds 430-461 | not run | `metrics.csv` files contain only seeds 202, 303, 400-429 |
| DINOv2 / CLIP baselines | not written / not run | README: extractors not written |
| Image representation analysis | complete (descriptive, includes Twinned, 154 images, 4-fold CV) | not on the 88/56 split |
| Simulator-augmented Classifier2 | protocol + code only; no results | archive ZIP not in repo; three-class test includes Twinned |
| Process-metadata fusion | scaffold only; no results; blocked on data (1 session, no images, 0 resolved frames; needs >= 3, target >= 12 sessions) | |
| Trajectory-ordering analysis | filename/order audit complete (1,124 frames, 3 trajectories, 0 missing / duplicate indices); soft Viterbi decoder implemented, never run (no six-state probability table, no validated `Bad` detector) | |
| Classifier2 reference (Justin) | documentation + code preserved; read-only; SimCLR pre-training recipe NOT available; reproduction is in `code/justin_classifier2_reproduction/` | |
| `paper_replicate/` | code + small early results (validation-level; 8 sealed test pairs); five-fold result not published; superseded by the later pipeline | |
| `paper_assets/` figures | built for the older report draft (v1.8, 28 test images) | superseded for the headline relabeled study |

Inconsistencies found (all in-repo, quoted or pointed):

1. `classification_baselines/README.md` lists `results/table_finetune.md`; no such file exists (existing: `table_paper_seeds.md`, `table_paper_seeds_with_finetune.md`, `table_all_30_splits.md`).
2. The README says baselines "0.81-0.91" and describes only 28 test images, utility-chosen epochs, SimCLR/random inits, heads `1nn,5nn,logreg` and ImageNet baselines "not run"; the relabeled runs have 56 test images, fixed 30 epochs (no utility set), ImageNet/ViT rows and a `prototype` head, and all ImageNet extractors ran.
3. Fine-tuning epoch rule: README / `finetune_baseline.py` docstring (epoch chosen on utility validation) vs family B (fixed 30, `finetune_baseline.py:63,66`; `paper/results_overview.md:48`).
4. Representation-analysis 5-NN numbers (0.832 / 0.884 / 0.896; 154 images incl. Twinned; 4-fold CV) vs baselines 5-NN on the 88/56 split (family B 5-NN: raw 0.848, SimCLR 0.883, ImageNet ResNet-18 0.916; family A 30 splits: raw 0.849, SimCLR 0.886): different populations and protocols; do not mix.
5. `classifier2/README.md` (6 outputs, `classify_image.py`) vs `TECHNICAL_REPORT.md`, `IMPLEMENTATION_GUIDE.md` and code (5 outputs; no `classify_image.py` in the folder).
6. Classifier2 data counts differ across README/TECHNICAL_REPORT (235 comparisons, 40 ideal) vs IMPLEMENTATION_GUIDE/`train_unified.py` (678 comparisons, 99 ideal); results 71.4% / 83.3% (report) vs 90.6% (guide) for "pairwise hold-out"; the definition of "correct" differs (ties and not-apply counted in `train_unified.py:574,577`).
7. `classifier2/classifier_training_code/bradley_terry_model.py:145-177` (tie hinge with margin 0.1, not-apply threshold -1) vs `train_unified.py:346,352` and all three documents (`|r1-r2|`, `ReLU(r1)+ReLU(r2)`).
8. `preprocess_images.py`: docstring/`apply_brightness` default 350% vs `preprocess_all_images`/CLI default 1.5.
9. `learning_curve.py` uses 300 samples per epoch vs 500 in `train_unified.py` and the documents; `TECHNICAL_REPORT.md` says "Epochs: 30 per training run" and does not mention 300.
10. Reward-head dropout is 0.1 in Classifier2 (`train_unified.py:304`) and in the simulator study (`simulator_study_common.py:252`), but 0.2 in the active-learning `BTModel` (`pairwise_active_learning_pipeline.py:112`) used by the process-metadata arms and described in `ACADEMIC_REPORT_DRAFT.md:62`. This is a difference between the Classifier2 reference recipe and the headline pipeline, not an error in either (the headline relabeled study trains a frozen-feature head with its own recipe: lr 3e-3, 3000 full-batch steps, per `paper/results_overview.md:6`).
11. `simulator_augmented...` evaluates Twinned(2 x 1) although the main project excludes Twinned.
12. `code/README.md` ("583/600 cells complete" for budget-aware calibration) and `code/active_learning_studies/pair_disjoint_not_image_disjoint/README.md` (fixed 3-vs-30 results "pending") describe older states; not verified against the later results.
13. `paper_replicate/results/static_peak_aware_reward_model_seed_042_to_303/`: name says seeds 042 to 303 but only seeds 42 and 79 are present.


<!-- ================= PART D ================= -->

# Part D — Reproduction of Justin's Classifier2 on the relabeled v1.8 data (frozen encoder), convergence study, and the final active-learning round

All paths are relative to `code/justin_classifier2_reproduction/` unless they start with `code/`. Every number below was recomputed from raw JSON files by `verify_numbers.py` (output: `results/verify_numbers.txt`) or copied from the generated summary files named next to it.

## D1. What this part is

Justin Meng (first author of the Classifier2 work) published a reward-model classifier ("Classifier2") in `https://github.com/ymeng3/Quantum`. This part runs **his unmodified training code** on this project's relabeled v1.8 data, using the same splits, seeds, ideal-image reference/test sets and metrics as the rest of the repository, and then uses it as the model inside the active-learning (AL) study.

- Upstream commit used: `bc19e167586da25ac314b5aa7c116e8d48141723` (2026-08-06). The two upstream files used are vendored byte-identically in `upstream/` (`train_unified.py` SHA-256 `88b0082169332f94aa83d7851338825933d766c25afa2179b6af4460e532d831`, `evaluate.py` SHA-256 `cd69d22e04b9ca8e82f2d38354df6434166e0d0e7dc9b0652a21ba811e4f7d61`; see `UPSTREAM.md`). `al_preflight.py consistency` re-checks this against the git object (result: identical).
- SimCLR encoder checkpoint: SHA-256 `076f620d30efc3abb702e16e3590f0776d571ec42ce94309714a123cf80ac25b`, byte-identical in his repo and in `code/classifier2/simclr_encoder_checkpoint/simclr_resnet18_encoder.pth`. His loader silently falls back to a random initialisation if the file is missing; our adapter asserts that every key loads ("0 missing, 0 unexpected keys" is printed in every run log).
- Only two approximations of his protocol are used (the second one was explicitly authorised by the project owner to make CPU experiments feasible): (i) the ResNet-18 encoder is **frozen** (BatchNorm in eval mode), and (ii) augmentation is replaced by a finite **bank of K = 32 pre-computed augmented views per image** (see D4). Nothing else in his recipe is changed except, in the "convergence-adjusted" variant, the number of epochs (see D6).
- Reserved confirmation seeds 430–461 were never used in this part (they were used only by the preregistered confirmation of the main relabeled study, Part A §7.2).

## D2. Justin's recipe, as executed (all constants verified in the vendored source by `al_preflight.py consistency`)

| Item | Value |
|---|---|
| Model | ResNet-18 trunk (`children[:-1]`, 512-d output) + head `Linear(512,256)–ReLU–Dropout(0.1)–Linear(256,5)`: one scalar reward per reconstruction type (5 outputs; Twinned is excluded from the data, so 4 are used) |
| Optimiser | AdamW, lr 1e-4, weight decay 1e-4 (over all parameters passed to the optimiser; in the frozen modes only the head receives gradients) |
| Schedule | `CosineAnnealingLR(T_max = epochs)`, stepped once per epoch |
| Gradient clipping | `clip_grad_norm_(max_norm = 1.0)` |
| Batch / epoch size | batch 16 (pairs); 500 sampled training pairs per epoch → ⌈500/16⌉ = 32 updates per epoch |
| Original length | 30 epochs = 960 updates |
| Sampling (his `UnifiedDataset`) | each training sample is drawn from one of three sources: **60 % human pairwise judgments**, **25 % ideal-reference anchoring** (70 % of these: ideal image of the type vs a random trajectory image; 30 %: ideal image of the type vs an ideal image of another type), **15 % "bad" images vs trajectory images**. If the pairwise pool is empty the sampler falls back to ≈ 85 % ideal anchoring / 15 % bad (this is condition B below) |
| Outcome losses | for outcome 1 or 2: Bradley–Terry `−logsigmoid(r_winner − r_loser)`; tie: `|r1 − r2|`; not_apply: `relu(r1) + relu(r2)` (all weights 1; the Confidence column is ignored in this project) |
| Training augmentation | `RandomAffine(degrees 5, translate 5 %, scale 0.95–1.05)` + `ColorJitter(brightness 0.2, contrast 0.2)`; evaluation transform: none |
| Inference | **win-rate classification**: for an image, compute `sigmoid(r_type(image) − r_type(reference))` against every reference ideal image of the *other* types, average per type, take the best type (`evaluate.compute_win_rate`) |
| Model used | the model after the **last** epoch (his `train()` returns the last-epoch model; `evaluate.py`'s default loads `best_model.pth` = lowest training loss, which we do not use) |

## D3. Data, splits and leakage handling for this part

- Data version `v1.8-relabeled`; Twinned excluded; Confidence ignored; **Split B** ("classifier2-style": pair-level 20 % hold-out, no validation set), seed-specific manifests identical to every earlier study. Ideal images: 88 reference / 56 test per seed. Discovery seeds: 202, 303, 400–429 (32); dev seeds 42/79/123 for checks only (dev seeds are never in any reported discovery number).
- Four test classes: 1×1, c(6×2), √13×√13, HTR.
- Example sizes (seed 202, `results/discovery_bank_300ep/manifest_seed202.json`): 10 initial groups, 103 pool groups, 34 test groups; 347 training judgments; 100 test judgments; 18 bad images; trajectory list 1,124 images of which 80 are removed because their content equals a held-out image.
- **Leakage audit** (`leakage_audit.py`, output `results/leakage_audit_all_seeds.{md,json}`; 35 seeds = 32 discovery + 3 dev; checks both file paths and SHA-256 of image bytes). Findings:
  - The earlier project split removed training groups that share a *path* with test groups only. Byte-identical copies stored under different filenames existed: e.g. train `114_RR220204A_440C_1738.bmp` == held-out `115_RR220204A_441C_1738.bmp`.
  - Raw human pairwise training judgments overlap held-out test pairs by content in **13 of 35 seeds** (max 1 image per seed in the audit table; one group of 4 judgments is affected per such seed). `JUSTIN_AL_ANALYSIS_PLAN.md` (written earlier) quotes "28 of 67 seeds" for the same phenomenon over a larger set of checked seeds; the 35-seed audit table is the verified, reproducible number.
  - Raw "bad" image lists overlap held-out pair-test images in 13/35 seeds (max 2 images). Justin's raw trajectory list overlaps held-out pair-test images in all 35 seeds (max 68 images) and held-out ideal-test images by content in all 35 seeds (max 18 images).
  - **Fix used in all Justin runs**: leaky judgments are dropped from training (rows removed from the initial set and pool for **all** strategies identically), leaky images are filtered from the bad/trajectory lists; splits themselves are unchanged. After filtering the audit table shows 0 overlap for every source actually used in training ("Sources actually used for training with ANY overlap: none").
  - Earlier non-Justin frozen-head studies in the repository had the same small content leaks (same 13/35 seeds for pairwise, ≤ 2 bad images) and were **not** re-run; the size of their effect is not quantified.
- Unknown by design: whether the SimCLR pre-training data overlaps with this project's test images. Recorded as **unknown** (not investigated, by project decision).

## D4. Implementation: how his code is run on CPU

`frozen_adapter.py` runs his **unmodified** `U.train()` and monkey-patches only the data/feature plumbing:

- `load_data` → our Split-B rows (after SHA filter); `UnifiedDataset._load_image` → in *bank mode* returns the cached 512-d encoder feature of one uniformly random view out of K = 32 views of that image; `BradleyTerryModel` → a guarded subclass that asserts the checkpoint loaded fully, freezes the encoder and keeps BatchNorm in eval mode, bypasses the encoder in bank mode, and saves only the head; `compute_loss` → a wrapper that records the loss per source and asserts (to 1e-3) that the decomposition equals his loss; his pairwise hold-out evaluation is disabled (we evaluate with our own, equal-checked, evaluators).
- **Feature bank** (`build_feature_bank.py`, file `results/feature_bank_K32.pt`, git-ignored because of size): 1,278 images × (1 clean feature + 32 augmented views), views made with his *own* training transform, augmentation RNG seed 20260101, ≈ 20 min on 4 CPU threads. The clean features equal both the framework's encoder output and Justin's own encoder output (max absolute difference 0.0, weights identical; `results/preflight_consistency.json`).
- Modes: `frozen_bank` (CPU, used for everything reported below except the bank validation), `frozen_pixels` (frozen encoder + exact live augmentation: "condition D"), `end_to_end` (encoder trained too; GPU).
- Conditions: **A** = all allowed human pairwise judgments of the seed's initial + pool groups (after SHA filter); **B** = no human pairwise judgments (only ideal anchoring and bad-image supervision; the sampler falls back to ≈ 85/15); **C** = like A but outcomes shuffled within reconstruction type (a label-information control); **D** = A with frozen encoder and live pixels. Important: A and B differ in the **sampling distribution** (60/25/15 vs ≈ 85/15), not only in the presence of human preferences. A control **B147** (= B with 147 samples per epoch, which matches only the number of ideal-anchor samples of A; 300 updates; ≈ 22 bad-image samples/epoch vs A's ≈ 75) was run; it does **not** resolve the confound.
- Typical per-run sampling statistics (seed 202, 300 epochs, `bank_seed202_A.json`): 149,998 training samples = 89,546 pairwise (59.7 %) + 37,802 ideal (25.2 %) + 22,652 bad (15.1 %); condition B: 0 pairwise, 127,487 ideal (85.0 %), 22,513 bad (15.0 %).

## D5. Frozen Justin classifier, original 30-epoch recipe (32 discovery seeds)

Source: `results/discovery_bank/` (96 runs), summary `results/discovery_bank_summary.md`, paired analysis `paired_analysis.py` (paired by seed; bootstrap 95 % CI over seeds, 10,000 resamples; sign-flip permutation p, 20,000 flips; Holm within family).

| Condition | ideal-image accuracy | preference AUC | preference accuracy |
|---|---|---|---|
| A | 0.674 | 0.918 | 0.833 |
| B | 0.772 | 0.881 | 0.797 |
| C | 0.539 | 0.841 | 0.754 |

Paired differences (points ×100): ideal accuracy A−B −9.8 [−11.8, −7.8] (A better in 1/32 seeds), A−C +13.6 [+11.9, +15.2], B−C +23.3 [+21.7, +24.9]; preference AUC A−B +3.7 [+2.6, +4.8], A−C +7.7 [+5.9, +9.6], B−C +4.0 [+2.0, +6.3] (all Holm-adjusted p ≤ 0.0004).

Per-class accuracy (mean over seeds; classes 1×1 / c(6×2) / √13×√13 / HTR): A 0.74 / 0.94 / 0.52 / 0.35; B 0.66 / 0.92 / 0.73 / 0.77; C 0.65 / 1.00 / 0.04 / 0.33. Mean confusion counts are in `results/discovery_bank_summary.md` (e.g. condition C almost never predicts √13: row √13 = [0.41, 10.12, 0.5, 2.97]).

Same-split reference classifiers (ideal accuracy, mean over the same 32 seeds; `code/active_learning_studies/classification_baselines/results/relabeled_v18_frozen` and `relabeled_v18_finetune_all`): SimCLR + logistic regression 0.891; ImageNet ResNet-18 + logistic regression 0.947; fine-tuned SimCLR ResNet-18 (cross-entropy) 0.805; fine-tuned ImageNet ResNet-18 0.940. Paired difference of Justin-A to each: −21.7 [−23.8, −19.5], −27.3 [−29.0, −25.6], −13.1 [−19.6, −5.4], −26.6 [−28.6, −24.6] points; Justin-B to fine-tuned SimCLR: −3.3 [−9.8, +4.2] (not significant).

Additional controls on the same 32 seeds (`results/extra_controls_comparison.md`):
- **100 epochs** (this also changes the cosine period to 100 and the number of updates to 3,200): A 0.746 / 0.936; B 0.766 / 0.887; C 0.582 / 0.871 (ideal accuracy / AUC). Versus 30 epochs: A +7.2 [+5.5, +8.9] acc, +1.8 AUC; B −0.6 acc, +0.6 AUC; C +4.4 acc, +3.0 AUC. In the 100-epoch results A−B accuracy is −2.0 [−4.0, −0.2] (Holm p 0.054), A−B AUC +4.9.
- **B147** (30 epochs, 147 samples/epoch): acc 0.698, AUC 0.875, per-class 0.65 / 0.92 / 0.68 / 0.44. A−B147: −2.4 [−3.9, −0.9] acc, +4.2 [+3.3, +5.2] AUC; original B − B147: +7.4 acc. Interpretation recorded in the repo: B147 matches only the ideal-anchor sample count, not the update count or bad-sample count, so it does not isolate the contribution of pairwise supervision.

## D6. Convergence study of the frozen classifier (dev seeds 42/79/123; training quantities only)

**Pre-registered before any run** in `CONVERGENCE_CRITERION.md`. No held-out accuracy/AUC was computed, printed or used.

- Diagnostics: for each (seed, label set) one **fixed set of 1,500 training samples** drawn once from Justin's own sampler (fixed RNG 987654, fixed augmented views) and kept for all schedules; loss on this set after every epoch, split by source (pairwise / ideal / bad); learning rate; pre-clipping gradient norm at every update. Verified that computing the diagnostics does not change training (epoch losses identical with and without).
- Label sets (annotation budgets): initial judgments only, +10, +30, +60 revealed pool judgments (fixed random draw), full pool (= condition A): 5 levels × 3 seeds = 15 runs per schedule length E ∈ {30, 100, 200, 300, 400}; E also sets the cosine period (T_max = E), so each E is a different schedule.
- Rule (written before running): E is "converged" if C1 (mean over the 15 runs of the relative improvement of the final fixed-sample loss, going from E to the next longer E′, is < 2 %) and C2 (every label-set level < 4 %). Cost cap: E ≤ 300 (≥ 10× the original cost); if nothing converges within the cap, use the largest E in the cap and report non-convergence.
- Total weighted fixed-sample loss (weights 0.60 / 0.25 / 0.15), mean of the 3 dev seeds (`results/convergence_decision_through_400.md`):

| label set | E=30 | 100 | 200 | 300 | 400 |
|---|---|---|---|---|---|
| initial only | .3116 | .2601 | .2330 | .2173 | .2072 |
| +10 | .3107 | .2630 | .2404 | .2260 | .2160 |
| +30 | .3416 | .2962 | .2727 | .2605 | .2535 |
| +60 | .3299 | .2808 | .2606 | .2509 | .2439 |
| full pool | .3409 | .3012 | .2823 | .2726 | .2663 |

- Mean improvement to the next schedule: 30→100 14.29 %, 100→200 8.10 %, 200→300 4.87 %, 300→400 3.40 %; worst level 16.44 / 10.40 / 6.73 / 4.68 % (level "initial only"). **No schedule passed.**
- Per source (mean of all 15 runs): pairwise .2698 → .2313 → .2059 → .1923 → .1822; ideal .3921 → .3009 → .2625 → .2429 → .2334; **bad .4471 → .4416 → .4574 → .4626 → .4645** (the bad-image loss slowly *rises* with longer schedules: a trade-off between objectives).
- Last-10 %-epochs change of the fixed-sample loss is only 0.02–0.07 %: the apparent plateau of every individual run is produced by the cosine learning rate going to 0, not by convergence — longer schedules still reach lower loss.
- Gradients: mean pre-clip norm ≈ 3–5, above the clip value 1.0 in 99.2–100 % of updates (fraction clipped: 1.000 / 0.998 / 0.995 / 0.994 / 0.992 for E = 30 / 100 / 200 / 300 / 400).
- **Decision by the pre-registered rule and cap: 300 epochs**, labelled "**not converged under the cost cap**". The 400-epoch run was made only to document the 300 → 400 step and does not change the decision.
- The **convergence-adjusted recipe** differs from Justin's original in exactly one input: epochs 30 → 300, which automatically changes the cosine period (T_max = 300) and the number of updates (960 → 9,600). Dropout, optimiser, lr, weight decay, batch, 500 samples/epoch, clipping, sampling proportions, anchoring, bad-image supervision, losses, augmentation bank and inference are unchanged. It is applied identically to every acquisition strategy. Original 30-epoch results are kept.

## D7. Convergence-adjusted frozen classifier (300 epochs), 32 discovery seeds

Source: `results/discovery_bank_300ep/` (96 runs), summary `results/discovery_bank_300ep_summary.md`, recipe comparison `results/classifier_recipe_comparison.md`.

| Condition | ideal-image accuracy (sd) | preference AUC (sd) | preference accuracy |
|---|---|---|---|
| A | 0.743 (0.040) | 0.944 (0.033) | 0.862 |
| B | 0.789 (0.045) | 0.871 (0.040) | 0.792 |
| C | 0.650 (0.073) | 0.858 (0.067) | 0.773 |

Paired differences (points; bootstrap 95 % CI; Holm p): ideal accuracy A−B −4.6 [−5.8, −3.6] (A better in 0 of 29 seeds with a difference, 3 ties), A−C +9.3 [+7.2, +11.3], B−C +13.9 [+11.6, +16.3]; preference AUC A−B +7.3 [+6.0, +8.6], A−C +8.6 [+6.5, +10.7], B−C +1.3 [−0.3, +2.9] (p 0.139).

Per-class accuracy (1×1 / c(6×2) / √13 / HTR): A 0.56 / 0.94 / 0.65 / 0.85; B 0.70 / 0.94 / 0.67 / 0.87; C 0.56 / 0.95 / 0.27 / 0.84. Mean confusion counts (rows = truth): A [[9.0, 3.88, 0.0, 3.12], [0.0, 15.09, 0.91, 0.0], [0.0, 1.22, 9.03, 3.75], [0.47, 0.41, 0.66, 8.47]]; B [[11.12, 2.03, 0.0, 2.84], [0.0, 15.03, 0.97, 0.0], [0.0, 0.75, 9.34, 3.91], [0.47, 0.41, 0.44, 8.69]]; C [[9.0, 4.25, 0.0, 2.75], [0.0, 15.25, 0.47, 0.28], [0.0, 4.34, 3.72, 5.94], [0.47, 0.5, 0.59, 8.44]].

Comparison with other classifiers (ideal accuracy, paired): Justin-A(300) − SimCLR+logreg −14.8 [−16.2, −13.4]; − ImageNet+logreg −20.4 [−22.0, −18.8]; − fine-tuned SimCLR −6.2 [−12.5, +1.2] (p 0.100); − fine-tuned ImageNet −19.7 [−21.4, −18.1]. Justin-B(300) − fine-tuned SimCLR −1.6 [−7.9, +5.8].

Three recipes side by side (ideal accuracy / preference AUC): A 0.674/0.918 → 0.746/0.936 → 0.743/0.944 (30 → 100 → 300 epochs); B 0.772/0.881 → 0.766/0.887 → 0.789/0.871; C 0.539/0.841 → 0.582/0.871 → 0.650/0.858. Paired 300 − 30: A acc +6.9 [+5.0, +8.7], AUC +2.6 [+2.1, +3.1]; B acc +1.7 [+0.1, +3.4], AUC −1.0 [−2.0, −0.1]; C acc +11.2 [+9.2, +13.2], AUC +1.7 [+0.2, +3.4]. Mean logged training loss over the last 5 epochs: A 0.333 / 0.290 / 0.260; B 0.290 / 0.222 / 0.181; C 0.405 / 0.374 / 0.352 (30 / 100 / 300 epochs).

Reading constraints that must accompany these numbers: A vs B is confounded by the sampler; B147 does not remove the confound; the 300-epoch recipe is not converged under the cap; no causal statement about "human preference labels" follows from A vs B. A > C shows that, under this recipe, label content carries information (ideal accuracy +9.3, AUC +8.6 points).

## D8. Augmentation-bank (K = 32) validation against exact live augmentation

`bank_validation.py`, `bank_validation_analysis.py`; outputs `results/bank_validation_dev/*.json`, `results/bank_validation_summary.md`.

- Design: dev seeds 42/79/123; condition-A rows; Justin's original 30-epoch recipe; frozen encoder with BatchNorm in eval; each method (bank, live) trained with two training seeds (s and s+1000), so the bank–live difference can be read against the run-to-run difference *within* a method. Fixed training-only diagnostic set of 200 samples; evaluation on the same clean images.
- Checks: live runs assert `encoder_max_abs_change_vs_checkpoint == 0.0` over the whole encoder state (parameters **and** BatchNorm running statistics/counters): 0.0 in all live runs.
- Results (bank − live, mean over the 2 training seeds, range over the 3 dev seeds; reference = mean absolute training-seed difference within a method): ideal accuracy 0.0000 (−0.0089 … +0.0089; reference 0.0238); preference AUC +0.0033 (0 … +0.0091; 0.0106); training loss last 5 epochs −0.0016 (−0.0051 … +0.0051; 0.0071); fixed-sample diagnostic loss +0.0031 (−0.0052 … +0.0139; 0.0081). Prediction agreement on the 56 test images: bank vs live 0.911–1.000; bank vs bank (two seeds) 0.821–1.000; live vs live 0.875–1.000. A live run takes ≈ 49 min with 1 thread (4 runs/seed).
- What this shows: on three dev seeds at 30 epochs there is no bank–live difference larger than the training-seed noise except one diagnostic-loss difference (seed 79: +0.0139 vs within-method 0.0024–0.0061). It is **not** an equivalence test. Not measured: 300 epochs (each cached view is reused ≈ 10× more often at 300 epochs than at 30 — arithmetic, not a measurement), and discovery seeds.

## D9. CPU benchmark of end-to-end training (`cpu_benchmark.py`, `results/cpu_benchmark/cpu_benchmark.json`)

Hardware: 4 vCPU Intel Xeon @ 2.80 GHz, 16.47 GB RAM, no GPU, PyTorch 2.16.0 CPU.

| | end-to-end (condition A) | frozen + live augmentation (D) |
|---|---|---|
| seconds per optimiser update (fixed batch) at 1 / 2 / 4 threads | 5.12 / 2.66 / 1.65 | 1.56 / 0.87 / 0.76 |
| real 3-epoch run (96 updates) | 155.2 s train (1.617 s/update, 51.7 s/epoch) + 6.3 s eval | 73.7 s (0.768 s/update, 24.6 s/epoch) + 8.9 s eval |
| extrapolated 30-epoch run | 25.9 min | 12.3 min |
| extrapolated 32 seeds: A only / A+B+C | 13.9 h / 41.6 h | 6.6 h / 19.9 h |
| peak RAM / CPU use | 2.02 GB / 3.94 cores | 2.02 GB / 3.91 cores |

Data loading costs 0.097 s per batch of 16 pairs (≈ 6 % of an end-to-end step): not the bottleneck. Only math-preserving engineering changes were made (string-key lookup in the bank, verified to give bit-identical 30-epoch losses). Extrapolations are from 3-epoch measurements. **No end-to-end result exists yet**: the CPU cost would compete with all other work, so the run was left to a GPU. `COLAB_END_TO_END.md` is a resumable five-cell Colab recipe (output on Google Drive, finished (seed, condition) runs are skipped on restart, 430–461 refused by default); conditions A, B, C end-to-end and D live-augmentation; dev seeds first.

## D10. Final active-learning round with the convergence-adjusted classifier

### Design (fixed in `JUSTIN_AL_ANALYSIS_PLAN.md` before any formal run)

- Same design as the main relabeled study (Part A), only the model/training differs. Unit of acquisition = one judgment (pair, reconstruction type). Initial labelled set = the judgments of 10 initial groups. Pool = all remaining training-group judgments. Checkpoints **10, 20, 30, 40, 50, 60** acquired judgments. Two modes, both primary: **single-shot** (each budget selected once from the model trained on the initial set only) and **sequential** (rounds of 10; nested selections).
- Strategies: Random (5 replicates `random`, `random_r1`…`random_r4`), Uncertainty, Core-set, Cluster-Margin (pairwise), Fisher D-optimal. Each needs only the single trained head (no ensembles). Same initial set, pool, reference images, trajectory and bad images for every strategy of a seed (manifest files are identical to those of the 30-epoch run: 32 of 32 compared).
- **Every fit trains from scratch** (fresh head, training seed = study seed; no warm start), using Justin's `train()` as in D2 with the cached bank. In the adjusted run: 300 epochs × 500 samples = 9,600 updates per fit.
- Endpoints: ideal-image accuracy (56 test images) and held-out preference AUC on decisive pairs (test pairs with a 1/2 winner); secondary: preference accuracy, log-loss.
- Statistics (`analyze_relabeled.py`, unchanged): per seed, strategy minus the mean of the 5 Random replicates; bootstrap 95 % CI over seeds (4,000 resamples); paired t-test p; Holm over the 4 strategies. Primary family: the **budget average** (arithmetic mean of the six checkpoint values; the scripts call it "AUBC" but it is not a trapezoid area); per-budget results are secondary. n = 32 seeds, 202, 303, 400–429.
- 608 result cells per run = 32 `initial_only` + 32 seeds × 9 strategy-families (5 Random + 4) × 2 modes; each with 6 checkpoints.

### Checks done before the formal run (all repeated for the 300-epoch recipe)

- Consistency (`al_preflight.py consistency`): vendored files identical to the commit; adapter calls the unmodified `U.train`; clean-feature bank = framework encoder = Justin encoder (max diff 0.0); the recipe constants are present in the training source; dropout 0.1.
- **Candidate-label masking** (`al_preflight.py masking`, dev seeds 42/79/123, `results/preflight_masking_300ep.log`): permuting or flipping the outcomes of all *unrevealed* pool judgments (in the info table and in the experiment's group tables) leaves every selection of Uncertainty, Core-set, Cluster-Margin and Fisher unchanged at budgets 10/30/60: 72/72 checks pass, and every selection is deterministic (72/72). Positive control: flipping *revealed* labels changes Uncertainty, Fisher and Cluster-Margin selections (3/3 seeds each) and does not change Core-set (it uses image features only).
- Budget/structure checks (`al_preflight.py cells DIR`) on all 32 seeds of both the 30-epoch and the 300-epoch run: number selected = budget, all unique and inside the pool, nested in sequential mode, n_training = initial + budget, updates = 32 × epochs, initial/pool sizes equal to the manifest, metric equality asserted at every evaluation. Result: "problems: none".
- Same-recipe training loss by budget (mean of last 5 epochs, 300 epochs; `convergence_by_budget.csv`): sequential 0.232 (budget 10) → 0.256 (budget 60); pairwise-part 0.170 → 0.221; this loss is on freshly sampled batches, rising with more revealed pairwise judgments.
- Cost: ≈ 64–67 s per fit with four processes in parallel (peak RSS ≈ 0.87 GB); 7,936–8,358 s per seed; whole run ≈ 17 h wall-clock on 4 cores. The 30-epoch run took 16.2 min per seed.

### Results (32 seeds). Absolute level (mean over seeds; `analysis_{sequential,single}/summary.md`)

Ideal-image accuracy of the Random family (mean of the 5 replicates) and the initial-only model:

| | initial only | @10 | @20 | @30 | @40 | @50 | @60 |
|---|---|---|---|---|---|---|---|
| 30 ep, sequential Random | 0.641 | 0.648 | 0.646 | 0.656 | 0.653 | 0.666 | 0.664 |
| 30 ep, single-shot Random | 0.641 | 0.641 | 0.649 | 0.653 | 0.657 | 0.663 | 0.670 |
| 300 ep, sequential Random | 0.725 | 0.721 | 0.724 | 0.724 | 0.731 | 0.732 | 0.732 |
| 300 ep, single-shot Random | 0.725 | 0.722 | 0.722 | 0.722 | 0.727 | 0.731 | 0.732 |

Preference AUC of Random (decisive test pairs): 30 ep sequential 0.893 (initial) → 0.898 / 0.905 / 0.906 / 0.909 / 0.908 / 0.910; 300 ep sequential 0.897 → 0.910 / 0.916 / 0.921 / 0.925 / 0.927 / 0.928; 30 ep single 0.893 → 0.899 / 0.901 / 0.903 / 0.909 / 0.909 / 0.912; 300 ep single 0.897 → 0.909 / 0.912 / 0.920 / 0.927 / 0.927 / 0.931. Per-strategy means with 95 % half-widths for every budget are in the four `summary.md` files:
`code/active_learning_studies/pair_disjoint_not_image_disjoint/results/relabeled_v18_justin_frozen_al{,_300ep}/analysis_{sequential,single}/summary.md`.

### Results: budget-average difference to Random (points ×100; bootstrap 95 % CI; Holm-adjusted p over 4 strategies)

Ideal-image accuracy:

| strategy | sequential 30 ep | sequential 300 ep | single-shot 30 ep | single-shot 300 ep |
|---|---|---|---|---|
| Uncertainty | −3.7 [−4.9, −2.6] (<0.001) | −2.3 [−3.4, −1.3] (0.001) | −4.3 [−5.5, −3.2] (<0.001) | −3.1 [−4.4, −1.8] (<0.001) |
| Core-set | −1.1 [−1.9, −0.4] (0.017) | +0.0 [−0.9, +0.9] (1.000) | −1.2 [−2.4, −0.2] (0.078) | −0.1 [−1.0, +0.8] (0.883) |
| Cluster-Margin | −2.3 [−3.5, −1.2] (0.002) | −1.5 [−2.6, −0.4] (0.045) | −4.2 [−5.2, −3.2] (<0.001) | −2.9 [−4.0, −1.9] (<0.001) |
| Fisher D-opt | +0.4 [−0.6, +1.5] (0.429) | +0.0 [−0.8, +0.8] (1.000) | +0.5 [−0.4, +1.6] (0.316) | +0.5 [−0.2, +1.3] (0.407) |

Preference AUC (decisive test pairs):

| strategy | sequential 30 ep | sequential 300 ep | single-shot 30 ep | single-shot 300 ep |
|---|---|---|---|---|
| Uncertainty | −0.6 [−1.3, +0.1] (0.393) | −1.3 [−2.2, −0.5] (0.015) | −0.4 [−1.1, +0.2] (0.457) | −2.0 [−3.0, −1.2] (0.001) |
| Core-set | +0.4 [−0.1, +1.0] (0.393) | +0.4 [−0.3, +1.0] (0.813) | +0.5 [−0.1, +1.0] (0.367) | +0.1 [−0.7, +0.9] (0.844) |
| Cluster-Margin | +0.5 [+0.1, +0.9] (0.087) | −0.4 [−1.1, +0.3] (0.813) | +0.3 [−0.2, +0.7] (0.457) | −0.8 [−1.5, −0.1] (0.099) |
| Fisher D-opt | +0.1 [−0.2, +0.5] (0.488) | +0.2 [−0.2, +0.7] (0.813) | +0.4 [+0.0, +0.7] (0.206) | +0.4 [−0.1, +0.9] (0.261) |

(Recomputed independently from the raw cell files in `results/verify_numbers.txt`: e.g. 300-epoch sequential ideal accuracy Uncertainty −2.33, Core-set +0.03, Cluster-Margin −1.50, Fisher +0.04; the 30-epoch sequential −3.69 / −1.15 / −2.34 / +0.42.) Per-budget paired differences with CIs and Holm p are in each analysis folder's `paired_vs_random.csv`; `aubc_and_labels_saved.csv` also holds the "labels saved" quantities of the same analysis.

Facts that are directly visible in the tables (no interpretation added): no strategy is significantly better than Random on either endpoint; Uncertainty and Cluster-Margin are significantly worse than Random on ideal accuracy under both recipes (Cluster-Margin sequential 300 ep is borderline, Holm p 0.045); Core-set's deficit in the 30-epoch run disappears at 300 epochs; Fisher is indistinguishable from Random in all cells; Uncertainty's AUC deficit is larger at 300 epochs than at 30. The absolute Random accuracy is ≈ 7 points higher under the 300-epoch recipe.

## D11. Limitations and open items of this part

1. The 300-epoch recipe is **not converged under the cost cap** (the 300 → 400 step still lowers the fixed-sample loss by 3.4 %; the bad-image loss rises).
2. The K = 32 augmentation bank is an approximation, validated only on three dev seeds at 30 epochs; no equivalence claim.
3. No end-to-end (encoder-trained) result exists yet; a resumable Colab recipe exists (`COLAB_END_TO_END.md`).
4. The A/B comparison is confounded by the sampling proportions; B147 does not remove this.
5. SimCLR pre-training overlap with the data: unknown. Earlier non-Justin studies share the small SHA leaks (13/35 seeds) and were not re-run.
6. Confirmation seeds 430–461 were not used by any Justin-recipe result (the main relabeled study's preregistered confirmation, Part A §7.2, used them separately). Candidate images of the whole pool are used for trajectory anchoring (images only, never outcomes), identically for all strategies.
7. `code/active_learning_studies/pair_disjoint_not_image_disjoint/justin_style_check.py` is an early re-implementation that was superseded (never produced results).

## D12. File map (this folder)

- Code: `frozen_adapter.py`, `run_reproduction.py`, `justin_al_study.py`, `build_feature_bank.py`, `convergence_study.py`, `convergence_decision.py`, `leakage_audit.py`, `al_preflight.py`, `bank_validation.py`, `cpu_benchmark.py`, `paired_analysis.py`, `summarize.py`, `classifier_recipe_comparison.py`, `al_recipe_comparison.py`, `verify_numbers.py`, `make_paper_assets.py`, `launch_al300.sh`.
- Documents: `UPSTREAM.md`, `CONVERGENCE_CRITERION.md`, `JUSTIN_AL_ANALYSIS_PLAN.md`, `COLAB_END_TO_END.md`, `COMPLETION_REPORT.md` (superseded), `UNIFIED_REPORT.md` (Chinese summary).
- Results: `results/discovery_bank{,_100ep,_300ep,_Bmatched}/` (+ `_summary.md`), `results/convergence_dev/`, `results/convergence_decision_*.md`, `results/bank_validation_dev/`, `results/cpu_benchmark/`, `results/leakage_audit_all_seeds.*`, `results/preflight_*`, `results/verify_numbers.txt`.
- Figures/tables for the write-up: `paper_assets/` (figures as PNG and PDF; tables as CSV and LaTeX).
- AL results: `code/active_learning_studies/pair_disjoint_not_image_disjoint/results/relabeled_v18_justin_frozen_al/` (30 ep) and `..._300ep/` (adjusted): `B_groups/{single,sequential}/`, manifests, config, `analysis_{sequential,single}/`.

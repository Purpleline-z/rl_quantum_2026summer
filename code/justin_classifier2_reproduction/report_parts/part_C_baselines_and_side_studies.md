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

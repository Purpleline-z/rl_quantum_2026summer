# Completion report (checked against the files on the branch `claude/fervent-allen-2jp1ct`, 2026-12-22)

Everything below was re-checked against the result files, not against notes: cell counts by `find`, accuracy numbers recomputed from the raw cell JSON, data-freeze exit codes from the log, tests by running them. Plain-language results are in `paper/results_overview.md` (items 1-17); the protocol status table is at the top of `paper/experiment_protocol.md`. The paper itself was not written (your instruction).

## 1. Headline (what the data say)

- **Classification accuracy of ideal images (the application endpoint): no active-learning strategy beats Random.** Anchors only (no pair labels) 0.891, initial groups 0.857, all pool labels 0.863, shuffled labels 0.760; all five strategies 0.86-0.88 at every budget; gains over Random in area under the budget curve are -0.1 to +0.4 points, Holm p = 1.0 (32 discovery seeds, Random averaged over 5 replicates), and the same on 32 confirmation seeds, on ImageNet features, with single-shot acquisition, rounds of 5, anchor weight 4, Split A, and the original v1.8 labels.
- **Pair-preference AUC: a small effect of about 1 point, Fisher D-optimal the most stable one.** Discovery +0.97 (Holm 0.015, 5 Random replicates); confirmation seeds: the preregistered analysis (2 Random replicates) gives +1.3 (Holm 0.071, criterion Holm < 0.05 **not met**), the post-hoc sensitivity analysis with 5 replicates gives +1.2 (Holm 0.021) and also Cluster-Margin +1.1 (Holm 0.044), Uncertainty +0.8 (Holm 0.044) and Core-set -1.5 (Holm 0.021, worse than Random); pooled 64 seeds Fisher +1.09 (Holm 0.0003), Cluster-Margin +0.98 (Holm 0.007) (exploratory); ImageNet features +1.6 (Holm 0.021); original labels +1.4 (Holm 0.001).
- **The wished-for statement "a strategy reaches Random's accuracy with X% fewer labels" is not supported by these data** (Random's accuracy curve is flat, so no label saving can be defined; the analysis code returns "n/a" by design).
- A simple classifier on the 88 reference images matches (SimCLR features + logistic regression 0.891) or beats (ImageNet ResNet-18 features 0.947, fine-tuned ImageNet ResNet-18 0.940, fine-tuned ViT-B/16 0.941) the reward model (0.86-0.89).
- One unconfirmed lead: cluster-quota (all heads), +1.1 accuracy points in both seed halves (item 15, 15b), not significant on the confirmation half (Holm 0.19).

## 2. Requirement-by-requirement evidence

| # | Requirement (source: your instructions) | Evidence | Status |
|---|---|---|---|
| 1 | Re-run the whole study on the relabeled data, old results not used | Data `v1.8-relabeled` (638 comparisons, 80 changed outcomes, 33 unlinked kept; `paper/data_notes.md`, `data/original data/...v1.8-relabeled.csv`); all runs read it (`RHEED_DATASET_VERSION`); main run folders below | done |
| 2 | Scope v1.8 only, Twinned excluded, Confidence ignored, no judgement on labelers | Log line "Excluding 108 Twinned(2 x 1)" in every run; 521 judgments / 168 pairs / 284 images; Confidence blanked (data_notes rule 5) | done |
| 3 | Pairwise labels (not binary) | Bradley-Terry with 1/2/tie/n-a outcomes (113/135/107/166), `frozen_encoder_reward_head.py` | done (`paper/method_section.md` still describes binary labels, deliberately untouched because you write the paper) |
| 4 | Strategies: Random, Uncertainty, Core-set, Cluster-Margin, Fisher D-optimal | `relabeled_main_study.py` `MAIN`; cells for all five in every study folder | done |
| 5 | Unit = one (pair, type) judgment, batch of 10, budgets 10..60, 10 initial groups, split B main | `jus.BUDGETS=(10..60)`, `ROUND=10`; main: 192 sequential cells for 32 seeds (+96 extra Random cells) | done |
| 6 | No validation set in the main experiment; ideal images 88 reference / 56 test | `data_freeze/` manifests, `exit_codes.txt`: 67 lines, 67 zeros (seeds 42, 79, 123, 202, 303, 400-461); split 88/56/0 SHA-256 audit | done |
| 7 | Convergence checked BEFORE comparing | `convergence_check.py`; `results/relabeled_v18_convergence`, `results/imagenet_convergence`; frozen recipe lr 3e-3, 3000 full-batch steps in `results/relabeled_v18/schedule.json`, committed before the main run (git history) | done |
| 8 | Fair comparison, all baselines re-run | Frozen-feature baselines x {1-NN, 5-NN, logistic, prototype}: 32 seeds (`classification_baselines/results/relabeled_v18_frozen`); fine-tuning ResNet-18 ImageNet/SimCLR/random: 32 seeds each (`relabeled_v18_finetune_all`, merged by `merge_finetune.py`: 32/32/32 rows); ViT-B/16 fine-tuning: 32 seeds (0.941; merged in `relabeled_v18_finetune_all`) | done |
| 9 | Single-shot acquisition (the original base unit) | `results/relabeled_v18_single`: 224 cells, 32 seeds; no strategy beats Random | done (it was run after the sequential study, which you criticised; reason and correction in `experiment_protocol.md`) |
| 10 | Discovery vs confirmation seeds, hypotheses fixed before confirmation | `paper/relabeled_v18_confirmation_preregistration.md` (committed before seeds 430-461 ran); `relabeled_v18_confirm`: 320 cells (224 + 96 extra Random replicates), 32 seeds; criterion Holm < 0.05 not met | done |
| 11 | Statistics: paired by seed, Holm, bootstrap CI, area under budget curve, labels saved with guard | `analyze_relabeled.py`; `results/*/analysis/{summary.md,paired_vs_random.csv,aubc_and_labels_saved.csv,curves.pdf}` | done |
| 12 | Check Random replicates agree (sanity) | summary.md "Random replicate 1 minus replicate 0"; Random is bit-identical across reruns (max abs diff 0) | done |
| 13 | Endpoint sanity / "why does shuffled labels give 0.76" | `relabeled_v18_main/B_groups/conditions` 128 cells: anchors 0.891, initial 0.857, full pool 0.863, shuffled 0.760 (recomputed today from raw cells); anchor-weight ablation (224 cells, weights 0.25/1/4/16 and pairs-only 0): item 9 | done |
| 14 | Strategy code correctness | `strategy_sanity.py`: 20/20 checks (4 rules x seeds 42, 79, 123, 202, 303) return exactly the pool (`results/relabeled_v18_sanity/strategy_sanity.json`); pytest `code_behavior_tests`: 266 passed (run 2026-12-22) | done |
| 15 | Sensitivity runs | rounds of 5 (12 seeds, 84 cells), anchor weight 4 (16 seeds, 112 cells), ImageNet features (16 seeds, 176 cells incl. conditions), Split A (16 seeds, 112 cells), 5 Random replicates (items 6, 8, 11, 16, 17) | done |
| 16 | Plan review against literature/common sense | Literature notes in `paper/related_work.md`, convergence + no-validation decisions in `experiment_protocol.md` | done (abstract-level reading of Ji 2023, Munjal 2022, Kottke 2017, Citovsky 2022, Shen 2025; no citation exists for the convergence rule, stated as common sense) |
| 17 | Compare with Justin's results | Read `ymeng3/quantum` (`Classifier2/CLASSIFIER2_REPORT.md`, `PROGRESS.md`): his positive results are a data-fraction learning curve (1 seed, 18 test pairs) and "pairwise training beats the prototype baseline" (41% vs 82%); no active-learning strategy comparison exists there. Our prototype head: 0.541 (his 41%), our reward model 0.86-0.89 (his 82% on 17 images) | done (explained to you in chat; the repo is the one I inferred from earlier references, not one you gave by name) |
| 18 | Original-label control with the new protocol | `results/oldlabels_v18_main`: 224 cells, 32 seeds; comparison `results/oldlabels_vs_relabeled_gain_comparison.csv` (`compare_label_versions.py`): same accuracy conclusion; 3 of 4 strategies significant on AUC vs 1 of 4, but gains do not differ significantly between label versions | done |
| 19 | Rules significant in the old study, run on the new data | `relabeled_v18_oldsig` (176 cells, 16 seeds) + `relabeled_v18_oldsig_confirm` (96 cells, 16 seeds); list and confirmation criterion written beforehand in `paper/old_significant_strategies_plan.md`; criterion not met (cluster-quota Holm 0.19) | done |
| 20 | Split A | `relabeled_v18_splitA`: 112 cells, 16 seeds; nothing significant | done (16 seeds, validation groups unused) |
| 21 | Extra Random replicates | r2-r4 for the 32 discovery seeds (96/96 cells) and the 32 confirmation seeds (96/96 cells); analyses regenerated (items 17, 18); the preregistered confirmation result (2 replicates) is kept and reported next to the 5-replicate sensitivity analysis | done |
| 22 | Do not write the paper | No paper text written; documents are protocol/results notes only | done |
| 23 | Reproducibility / delivery | Everything committed and pushed to `claude/fervent-allen-2jp1ct` (`git status` clean at the time of writing); no PR created; no secrets committed; feature caches `*.pt` are gitignored and rebuildable (`build_feature_cache.py`, about 2 min) | done |

## 3. Not done or limited (listed so they are not silently dropped)

- ViT-B/16 fine-tuning uses a fixed lr of 2e-5 and 30 epochs, not tuned (no validation set).
- Extra Random replicates were not added for the secondary studies (single-shot, batch 5, ImageNet, anchor 4, Split A, old-label control, old-significant rules).
- Graph strategy (Justin's) was postponed on your instruction.
- Split A used 16 seeds, and its 20 validation groups were not used for any calibration.
- Old-significant-rules check used 8 rules x 16 seeds (+16 confirmation seeds for 3 rules).
- `paper/method_section.md` still formulates labels as binary (your paper; not edited).
- Optional cleanup: `hash_image_manifest.py` (earlier helper) could be deleted if you do not want it.

## 4. Decisions made on your behalf (reversible)

- Recipe lr 3e-3 / 3000 steps chosen by the training-loss convergence rule on development seeds, no strategy results used; held-out log-loss gets worse with more steps, so AUC and accuracy are the reported endpoints.
- No temperature calibration (no validation set).
- Random = mean of replicates; extra replicates change AUC gains by about 0.2 points (item 17).
- The repo `ymeng3/quantum` was assumed to be Justin's; if you meant another one, the Justin comparison (item 17 above) should be redone.

## 5. Open decision for you

How to present the results: your latest message said Justin's classifier is the focus of the application paper (he is first author), with the active-learning study as the add-on. The honest reading of this study for that paper is: reference images are enough for the accuracy on ideal images (a plain logistic regression on the same features reaches 0.891), and active selection of pair labels does not raise it; it raises pair-preference AUC by about 1 point (Fisher D-optimal).

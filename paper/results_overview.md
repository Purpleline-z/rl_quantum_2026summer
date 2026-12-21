# Results overview: relabeled v1.8 data (written for the author; not paper text)

All numbers are from this repository's `code/active_learning_studies/` runs on `v1.8-relabeled` (521 judgments, 168 pair groups; Twinned excluded; confidence ignored). CPU only.

## What was run
- **Setup**: frozen SimCLR features, small reward head, recipe fixed by a convergence rule (lr 3e-3, 3000 full-batch steps; `results/relabeled_v18_convergence`, development seeds 42/79/123, not used in any comparison). Ideal images per seed: 88 reference / 56 test / no validation set. Pair split: classifier2-style (20% of groups held out as test; groups sharing an image with them dropped). Unit: one (pair, type) judgment. Start: the 10 initial groups. Rounds of 10 judgments up to 60. Strategies: Random (2 replicates), Uncertainty, Core-set, Cluster-Margin, Fisher D-optimal.
- **Discovery set**: 32 seeds (202, 303, 400-429), `results/relabeled_v18_main`. **Confirmation set**: 32 new seeds (430-461), `results/relabeled_v18_confirm`, hypotheses written beforehand in `paper/relabeled_v18_confirmation_preregistration.md`. Pooled 64-seed table: `results/relabeled_v18_pooled` (exploratory).
- **Reference conditions** (discovery seeds): anchors only, initial groups only, all pool labels, all pool labels with winners shuffled within type.
- **Classification baselines** (reference images only, no pair labels, same split): 32 seeds frozen features (`classification_baselines/results/relabeled_v18_frozen`), fine-tuning on 14 seeds (`..._finetune`).
- Analysis script: `analyze_relabeled.py` (paired by seed; Holm correction; bootstrap CIs). Tables and figure: `results/*/analysis/` (`summary.md`, `paired_vs_random.csv`, `aubc_and_labels_saved.csv`, `curves.pdf`).

## Findings
1. **Ideal-image type accuracy does not depend on pair labels or strategy.** Anchors only 0.891; initial groups only 0.857; all pool labels 0.863; every strategy 0.86-0.88 at every budget; no paired difference to Random is significant (all Holm p = 1.0 in discovery and confirmation). With shuffled labels accuracy falls to 0.760, so labels are not ignored, but correct labels do not raise accuracy above anchors alone.
2. **Held-out preference AUC rises with labels, and strategies differ slightly.** Initial 0.893 -> Random at 60 judgments 0.906 -> all pool labels 0.918; shuffled labels 0.596 (labels carry real signal). Area under the budget curve, strategy minus Random (points of AUC):

| strategy | discovery (32) | confirmation (32), Holm p | pooled (64, exploratory), Holm p |
|---|---|---|---|
| Fisher D-optimal | +1.2 (p 0.006) | +1.3 (0.071) | +1.25 (0.0007) |
| Cluster-Margin | +1.0 (0.106) | +1.2 (0.082) | +1.1 (0.013) |
| Uncertainty | +0.4 (0.51) | +1.0 (0.082) | +0.65 (0.15) |
| Core-set | +1.0 (0.096) | -1.4 (0.071) | -0.2 (0.64) |

   Pre-registered confirmation criterion (Holm p < 0.05) was **not met** by any strategy; Fisher D-optimal and Cluster-Margin replicate in direction and size (unadjusted p 0.018 and 0.041), Core-set does not replicate (sign flips). The pooled table is exploratory and was chosen after seeing both sets.
3. **Size of the effect.** The strategy gains are about 1 point of AUC on a curve that Random itself moves by under 1 point between 10 and 60 judgments (all pool labels: +2.5 over initial). "Labels saved" is therefore only defined for the preference AUC and is very sensitive: pooled, Fisher reaches Random's 60-judgment AUC at the first checkpoint (10 judgments; bootstrap interval 64%-83% saved, 83% is the maximum the grid can show). It is **not** defined for accuracy (Random's curve is flat), and it describes a gain of under one AUC point.
4. **Baselines using only the 88 reference images beat the reward model on this endpoint.** Accuracy (mean over seeds): ImageNet ResNet-18 features + logistic regression 0.947; ImageNet ViT-B/16 0.941; ImageNet ResNet-50 0.930; raw 64x64 pixels + logistic regression 0.912; SimCLR features + logistic regression 0.891 (1-NN 0.879); fine-tuned ResNet-18 from ImageNet 0.931, from random 0.857, from SimCLR 0.783 (14 seeds, large spread for SimCLR). The reward model with pair labels reaches 0.86-0.88.
5. **Convergence note.** Training loss keeps falling slowly with more steps, held-out preference log-loss gets worse with more steps (over-confidence) while accuracy and AUC are flat; log-loss is therefore only a secondary metric, and no temperature calibration was done (no validation set).

6. **Follow-up with ImageNet ResNet-18 features instead of SimCLR (same recipe, 16 seeds, exploratory; `results/relabeled_v18_imagenet`).** Ideal-image accuracy is higher (0.93-0.95) but again independent of labels and strategy: anchors only 0.942, initial 0.935, all pool labels 0.924, shuffled 0.812; no strategy difference (Holm p >= 0.27). Preference AUC: anchors only 0.871, initial 0.896, Random at 60 0.922, all pool 0.931. Fisher D-optimal again leads, +1.6 points of AUC area (95% CI +0.7..+2.6, Holm p = 0.021 over four strategies); Uncertainty +0.9 (p 0.23); Cluster-Margin and Core-set about 0. The feature-independent pattern (accuracy saturated by anchors, Fisher D-optimal a small plus on preference AUC) is consistent with the SimCLR results; the convergence rule was re-checked on these features (`results/imagenet_convergence`: same lr 3e-3 and 3000 steps used).

7. **Checks done after the runs.** Unit tests: 266 passed. Data-freeze audit (`generate_data_freeze_manifest.py`, SHA-256 identity, 88/56/0 split, relabeled data) passed for every seed run (42, 79, 123, 202, 303, 400-461; `results/relabeled_v18/data_freeze/`): no image identity shared between reference, test and the pair universe. Random replicate 1 vs 0 differences are within noise at every budget (sanity table in each `summary.md`). Composition of what each strategy picks (budget 60, SimCLR discovery seeds; `results/relabeled_v18_main/analysis/selected_judgments_composition.csv`): share of decisive / tie / n-a judgments is 48 / 21 / 32% for Random (same as the pool), Core-set 48 / 26 / 26%, Fisher D-optimal 32 / 19 / 49%, Uncertainty 24 / 39 / 37%, Cluster-Margin 30 / 33 / 37%. So Fisher's AUC advantage does not come from asking for more decisive answers; it asks mostly for judgments the expert marked 'not applicable' (the type is absent), and it spreads over fewer distinct pairs (42 vs 48 for Random). This is a description, not a tested mechanism.

8. **Single-shot acquisition (all K judgments chosen at once from the initial model; 32 seeds, discovery seeds; `results/relabeled_v18_single`).** No strategy beats Random: preference-AUC area vs Random: Fisher +0.3 (95% CI -0.3..+0.9, Holm p 0.76), Cluster-Margin -0.3, Uncertainty -0.8 (p 0.17), Core-set -0.8 (p 0.30); ideal-image accuracy again no difference (Holm p >= 0.46). So the small Fisher D-optimal / Cluster-Margin advantage seen with rounds of 10 (item 2) does not appear when all labels are chosen at once; it needs the model to be updated between rounds.

9. **Why correct pair labels do not raise accuracy above the anchors (diagnostic, 16 seeds, `results/relabeled_v18_anchor_ablation`).** Varying the weight of the reference-anchor loss (default 0.25): anchors only 0.88 at every weight; all pool labels 0.852 (weight 0.25), 0.862 (1), 0.873 (4), 0.890 (16); initial only 0.848 -> 0.869. So at the default weight the pair loss pulls the head away from what the anchors teach and lowers accuracy by about 3 points; with a large anchor weight accuracy returns to the anchors-only level (0.89 vs 0.88, no clear gain) while preference AUC stays at 0.92. This supports the reading that pair labels carry little class information beyond the reference images. The default weight 0.25 was kept for all main runs (no validation set to tune it on); the ablation is exploratory.

10. **Rounds of 5 judgments instead of 10 (12 seeds, exploratory; `results/relabeled_v18_batch5`).** Preference-AUC area vs Random: Fisher +0.4 (95% CI -0.4..+1.5), Cluster-Margin +0.65, Uncertainty -0.1, Core-set 0.0; none significant. With only 12 seeds the interval is about +-1 point, so this neither confirms nor contradicts the +1.2 seen with rounds of 10; the Fisher advantage is smaller here. Ideal-image accuracy: Uncertainty +0.95 points (Holm p 0.022) and Cluster-Margin +1.3 (p 0.055) over Random; this appears in no other run (64 seeds with rounds of 10 show 0.0 to +0.3) and should be treated as chance unless replicated.

11. **Anchor-loss weight 4 for every fit (16 seeds, exploratory; `results/relabeled_v18_anchor4`).** Preference-AUC area vs Random: Cluster-Margin +1.3 (95% CI +0.7..+2.0, Holm p 0.004), Fisher +0.95 (p 0.31), Uncertainty +0.55 (p 0.31), Core-set +0.2; ideal-image accuracy: no strategy differs (all Holm p >= 0.25). So the direction (Cluster-Margin and Fisher a small plus on preference AUC, nothing on accuracy) holds with a different anchor weight, with the order of the two leaders changing between settings. The step count was not re-checked for this weight.

## What this means for the target statement
"A strategy reaches Random's classification accuracy with far fewer labels" cannot be supported on ideal-image accuracy: the curve is flat from zero labels. On held-out preference AUC there is a small, fairly consistent advantage for Fisher D-optimal (and Cluster-Margin) that did not reach the pre-registered threshold on the fresh seeds.

## Caveats
- 56 test images per seed (about +-0.045 accuracy per seed); preference test sets are 34 groups with 38-60 decisive judgments per seed.
- Preference endpoint decisive rows only; ties and n/a are not scored.
- Fine-tuning baselines: 14 seeds, 30 epochs fixed (no validation set), CPU.
- Convergence rule and recipe were fixed on SimCLR features; other features would need their own check.

## Not run (ready to run with the same driver)
- Single-shot acquisition and batch size 5 as sensitivity checks, split A (with validation groups), extra Random replicates (`RELABELED_EXTRA_RANDOM=1`).

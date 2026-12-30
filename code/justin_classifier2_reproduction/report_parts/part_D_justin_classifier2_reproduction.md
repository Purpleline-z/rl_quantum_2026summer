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

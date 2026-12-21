# Data note: v1.8-relabeled (text for the report / README)

## What the dataset is

`v1.8-relabeled` is the v1.8 pairwise export (638 comparisons) in which 80 comparisons carry the
outcome from a later export (2026-09-15) in which they had been relabeled. The laboratory regards
the later outcomes as the correct ones, so they replace the v1.8 outcomes. Nothing else changes:
the same 638 comparisons, the same image files, the same order and columns. The scope is v1.8.

File: `data/original data/Quantum Label Data - Pairwise_Comparisonv1.8-relabeled.csv`
(select it with `dataset_version = "v1.8-relabeled"`; the absolute-label file is the v1.8 one).

## Rules applied

1. A v1.8 comparison is linked to the later export through its labeling timestamp (to the second),
   its reconstruction type, and its labeler. Anchors are rows whose key is unique on both sides; the
   resulting image mapping was perfectly self-consistent (506 anchors, no disagreeing vote), then
   extended to rows with a unique remaining candidate.
2. Linked comparisons whose outcome differs use the new outcome (80 rows).
3. Comparisons that could not be linked (33 rows) keep their v1.8 outcome.
4. Image files are the v1.8 files; no new image is used.
5. The `Confidence` column is not used (blanked), so every comparison has weight 1.0.
6. Each row records its origin in `Label_Source` (`v1.8_unchanged` 525, `relabeled_2026-09` 80,
   `v1.8_unlinked_kept` 33) and keeps the v1.8 outcome and labeler in `Original_Winner`,
   `Original_Labeler`.

## Effect on the four active types (1x1, c6x2, RT13, HTR; Twinned excluded)

| | v1.8 | v1.8-relabeled |
|---|---|---|
| rows | 521 | 521 |
| decisive (`1` or `2`) | 264 | 248 |
| `tie` | 73 | 107 |
| `not_apply` | 184 | 166 |

68 of the 521 rows changed outcome (the other 12 changed rows are Twinned, which is excluded).

## Dates

The 80 replacement outcomes are recorded in the later export with labeling times in 2026-09
(export dated 2026-09-15); the v1.8 outcomes they replace were recorded 2025-12 to 2026-01.
The export also contains nine conflict adjudications dated 2026-11-30; all nine are Twinned, which
is excluded here, so they do not affect any experiment.

## Not used

The later export also holds 1,380 comparisons beyond v1.8, per-frame binary labels, and a derived
table of 429,859 pair outcomes. They are outside the v1.8 scope and are not used.

## Reproduce

`python code/active_learning_program/build_relabeled_pairwise_csv.py --v18 <v1.8 csv> --human-pairs
<historical-human-pairs.csv> --frames <frames.csv> --out <output csv>` (the two later-export files
come from the dataset package and are not committed).

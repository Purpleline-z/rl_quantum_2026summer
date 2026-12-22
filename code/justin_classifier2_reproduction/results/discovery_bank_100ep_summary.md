# Justin Classifier2 recipe, bank: 32 seeds (202..429), conditions ['A', 'B', 'C']

| condition | ideal accuracy mean (sd) | preference AUC mean (sd) | preference accuracy |
|---|---|---|---|
| A | 0.746 (0.060) | 0.936 (0.033) | 0.849 |
| B | 0.766 (0.041) | 0.887 (0.040) | 0.792 |
| C | 0.582 (0.067) | 0.871 (0.071) | 0.791 |

## Paired differences, ideal-image accuracy (points = x100)

| contrast | mean diff | 95% CI | seeds + / - | p (perm) | Holm p |
|---|---|---|---|---|---|
| A - B | -2.0 | [-4.0, -0.2] | 9/15 | 0.0536 | 0.0536 |
| A - C | +16.4 | [+14.1, +18.8] | 32/0 | 0.0000 | 0.0001 |
| B - C | +18.4 | [+15.7, +21.1] | 32/0 | 0.0000 | 0.0001 |

## Paired differences, preference AUC (points = x100)

| contrast | mean diff | 95% CI | seeds + / - | p (perm) | Holm p |
|---|---|---|---|---|---|
| A - B | +4.9 | [+3.8, +6.1] | 30/1 | 0.0000 | 0.0001 |
| A - C | +6.5 | [+4.6, +8.8] | 27/5 | 0.0000 | 0.0001 |
| B - C | +1.6 | [-0.4, +3.7] | 18/14 | 0.1361 | 0.1361 |

## Ideal-image accuracy vs existing classifiers on the same seeds/splits (paired by seed; points = x100)

| Justin cond | baseline | baseline mean | cond mean | diff | 95% CI | p | Holm p |
|---|---|---|---|---|---|---|---|
| A | SimCLR + logistic regression | 0.891 | 0.746 | -14.5 | [-16.6, -12.3] | 0.0000 | 0.0002 |
| A | ImageNet ResNet-18 + logistic regression | 0.947 | 0.746 | -20.1 | [-22.2, -18.1] | 0.0000 | 0.0002 |
| A | fine-tuned SimCLR ResNet-18 (CE) | 0.805 | 0.746 | -5.9 | [-12.2, +1.5] | 0.1177 | 0.1177 |
| A | fine-tuned ImageNet ResNet-18 (CE) | 0.940 | 0.746 | -19.4 | [-21.7, -17.1] | 0.0000 | 0.0002 |
| B | SimCLR + logistic regression | 0.891 | 0.766 | -12.4 | [-14.1, -10.8] | 0.0000 | 0.0002 |
| B | ImageNet ResNet-18 + logistic regression | 0.947 | 0.766 | -18.1 | [-19.7, -16.5] | 0.0000 | 0.0002 |
| B | fine-tuned SimCLR ResNet-18 (CE) | 0.805 | 0.766 | -3.9 | [-10.2, +3.6] | 0.2982 | 0.2982 |
| B | fine-tuned ImageNet ResNet-18 (CE) | 0.940 | 0.766 | -17.4 | [-19.0, -15.7] | 0.0000 | 0.0002 |
| C | SimCLR + logistic regression | 0.891 | 0.582 | -30.9 | [-33.2, -28.5] | 0.0000 | 0.0002 |
| C | ImageNet ResNet-18 + logistic regression | 0.947 | 0.582 | -36.5 | [-38.8, -34.3] | 0.0000 | 0.0002 |
| C | fine-tuned SimCLR ResNet-18 (CE) | 0.805 | 0.582 | -22.3 | [-28.6, -15.0] | 0.0000 | 0.0002 |
| C | fine-tuned ImageNet ResNet-18 (CE) | 0.940 | 0.582 | -35.8 | [-38.4, -33.2] | 0.0000 | 0.0002 |

## Mean per-class accuracy and confusion (rows = truth, cols = predicted; classes (1 x 1), c(6 x 2), (√13 x √13), HTR)

- A: per-class accuracy (1 x 1) 0.68, c(6 x 2) 0.94, (√13 x √13) 0.60, HTR 0.75
  mean confusion counts: [[10.84, 3.88, 0.0, 1.28], [0.0, 15.09, 0.91, 0.0], [0.0, 2.56, 8.38, 3.06], [1.34, 0.47, 0.72, 7.47]]
- B: per-class accuracy (1 x 1) 0.59, c(6 x 2) 0.94, (√13 x √13) 0.69, HTR 0.88
  mean confusion counts: [[9.41, 3.84, 0.0, 2.75], [0.0, 15.03, 0.97, 0.0], [0.0, 0.59, 9.69, 3.72], [0.47, 0.41, 0.34, 8.78]]
- C: per-class accuracy (1 x 1) 0.64, c(6 x 2) 1.00, (√13 x √13) 0.06, HTR 0.55
  mean confusion counts: [[10.31, 4.81, 0.0, 0.88], [0.03, 15.97, 0.0, 0.0], [1.16, 8.66, 0.84, 3.34], [3.56, 0.59, 0.38, 5.47]]

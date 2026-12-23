# Justin Classifier2 recipe, bank: 32 seeds (202..429), conditions ['A', 'B', 'C']

| condition | ideal accuracy mean (sd) | preference AUC mean (sd) | preference accuracy |
|---|---|---|---|
| A | 0.743 (0.040) | 0.944 (0.033) | 0.862 |
| B | 0.789 (0.045) | 0.871 (0.040) | 0.792 |
| C | 0.650 (0.073) | 0.858 (0.067) | 0.773 |

## Paired differences, ideal-image accuracy (points = x100)

| contrast | mean diff | 95% CI | seeds + / - | p (perm) | Holm p |
|---|---|---|---|---|---|
| A - B | -4.6 | [-5.8, -3.6] | 0/29 | 0.0000 | 0.0001 |
| A - C | +9.3 | [+7.2, +11.3] | 30/1 | 0.0000 | 0.0001 |
| B - C | +13.9 | [+11.6, +16.3] | 32/0 | 0.0000 | 0.0001 |

## Paired differences, preference AUC (points = x100)

| contrast | mean diff | 95% CI | seeds + / - | p (perm) | Holm p |
|---|---|---|---|---|---|
| A - B | +7.3 | [+6.0, +8.6] | 32/0 | 0.0000 | 0.0001 |
| A - C | +8.6 | [+6.5, +10.7] | 29/3 | 0.0000 | 0.0001 |
| B - C | +1.3 | [-0.3, +2.9] | 16/16 | 0.1394 | 0.1394 |

## Ideal-image accuracy vs existing classifiers on the same seeds/splits (paired by seed; points = x100)

| Justin cond | baseline | baseline mean | cond mean | diff | 95% CI | p | Holm p |
|---|---|---|---|---|---|---|---|
| A | SimCLR + logistic regression | 0.891 | 0.743 | -14.8 | [-16.2, -13.4] | 0.0000 | 0.0002 |
| A | ImageNet ResNet-18 + logistic regression | 0.947 | 0.743 | -20.4 | [-22.0, -18.8] | 0.0000 | 0.0002 |
| A | fine-tuned SimCLR ResNet-18 (CE) | 0.805 | 0.743 | -6.2 | [-12.5, +1.2] | 0.1004 | 0.1004 |
| A | fine-tuned ImageNet ResNet-18 (CE) | 0.940 | 0.743 | -19.7 | [-21.4, -18.1] | 0.0000 | 0.0002 |
| B | SimCLR + logistic regression | 0.891 | 0.789 | -10.2 | [-11.8, -8.5] | 0.0000 | 0.0002 |
| B | ImageNet ResNet-18 + logistic regression | 0.947 | 0.789 | -15.8 | [-17.5, -14.1] | 0.0000 | 0.0002 |
| B | fine-tuned SimCLR ResNet-18 (CE) | 0.805 | 0.789 | -1.6 | [-7.9, +5.8] | 0.6804 | 0.6804 |
| B | fine-tuned ImageNet ResNet-18 (CE) | 0.940 | 0.789 | -15.1 | [-16.8, -13.4] | 0.0000 | 0.0002 |
| C | SimCLR + logistic regression | 0.891 | 0.650 | -24.1 | [-26.6, -21.4] | 0.0000 | 0.0002 |
| C | ImageNet ResNet-18 + logistic regression | 0.947 | 0.650 | -29.7 | [-32.4, -26.8] | 0.0000 | 0.0002 |
| C | fine-tuned SimCLR ResNet-18 (CE) | 0.805 | 0.650 | -15.5 | [-22.4, -7.8] | 0.0006 | 0.0006 |
| C | fine-tuned ImageNet ResNet-18 (CE) | 0.940 | 0.650 | -29.0 | [-31.8, -26.1] | 0.0000 | 0.0002 |

## Mean per-class accuracy and confusion (rows = truth, cols = predicted; classes (1 x 1), c(6 x 2), (√13 x √13), HTR)

- A: per-class accuracy (1 x 1) 0.56, c(6 x 2) 0.94, (√13 x √13) 0.65, HTR 0.85
  mean confusion counts: [[9.0, 3.88, 0.0, 3.12], [0.0, 15.09, 0.91, 0.0], [0.0, 1.22, 9.03, 3.75], [0.47, 0.41, 0.66, 8.47]]
- B: per-class accuracy (1 x 1) 0.70, c(6 x 2) 0.94, (√13 x √13) 0.67, HTR 0.87
  mean confusion counts: [[11.12, 2.03, 0.0, 2.84], [0.0, 15.03, 0.97, 0.0], [0.0, 0.75, 9.34, 3.91], [0.47, 0.41, 0.44, 8.69]]
- C: per-class accuracy (1 x 1) 0.56, c(6 x 2) 0.95, (√13 x √13) 0.27, HTR 0.84
  mean confusion counts: [[9.0, 4.25, 0.0, 2.75], [0.0, 15.25, 0.47, 0.28], [0.0, 4.34, 3.72, 5.94], [0.47, 0.5, 0.59, 8.44]]

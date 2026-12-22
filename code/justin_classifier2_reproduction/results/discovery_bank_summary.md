# Justin Classifier2 recipe, bank: 32 seeds (202..429), conditions ['A', 'B', 'C']

| condition | ideal accuracy mean (sd) | preference AUC mean (sd) | preference accuracy |
|---|---|---|---|
| A | 0.674 (0.052) | 0.918 (0.037) | 0.833 |
| B | 0.772 (0.049) | 0.881 (0.044) | 0.797 |
| C | 0.539 (0.046) | 0.841 (0.066) | 0.754 |

## Paired differences, ideal-image accuracy (points = x100)

| contrast | mean diff | 95% CI | seeds + / - | p (perm) | Holm p |
|---|---|---|---|---|---|
| A - B | -9.8 | [-11.8, -7.8] | 1/30 | 0.0000 | 0.0001 |
| A - C | +13.6 | [+11.9, +15.2] | 32/0 | 0.0000 | 0.0001 |
| B - C | +23.3 | [+21.7, +24.9] | 32/0 | 0.0000 | 0.0001 |

## Paired differences, preference AUC (points = x100)

| contrast | mean diff | 95% CI | seeds + / - | p (perm) | Holm p |
|---|---|---|---|---|---|
| A - B | +3.7 | [+2.6, +4.8] | 29/3 | 0.0000 | 0.0001 |
| A - C | +7.7 | [+5.9, +9.6] | 29/3 | 0.0000 | 0.0001 |
| B - C | +4.0 | [+2.0, +6.3] | 23/9 | 0.0004 | 0.0004 |

## Ideal-image accuracy vs existing classifiers on the same seeds/splits (paired by seed; points = x100)

| Justin cond | baseline | baseline mean | cond mean | diff | 95% CI | p | Holm p |
|---|---|---|---|---|---|---|---|
| A | SimCLR + logistic regression | 0.891 | 0.674 | -21.7 | [-23.8, -19.5] | 0.0000 | 0.0002 |
| A | ImageNet ResNet-18 + logistic regression | 0.947 | 0.674 | -27.3 | [-29.0, -25.6] | 0.0000 | 0.0002 |
| A | fine-tuned SimCLR ResNet-18 (CE) | 0.805 | 0.674 | -13.1 | [-19.6, -5.4] | 0.0023 | 0.0023 |
| A | fine-tuned ImageNet ResNet-18 (CE) | 0.940 | 0.674 | -26.6 | [-28.6, -24.6] | 0.0000 | 0.0002 |
| B | SimCLR + logistic regression | 0.891 | 0.772 | -11.9 | [-13.9, -10.2] | 0.0000 | 0.0002 |
| B | ImageNet ResNet-18 + logistic regression | 0.947 | 0.772 | -17.5 | [-19.4, -15.7] | 0.0000 | 0.0002 |
| B | fine-tuned SimCLR ResNet-18 (CE) | 0.805 | 0.772 | -3.3 | [-9.8, +4.2] | 0.3860 | 0.3860 |
| B | fine-tuned ImageNet ResNet-18 (CE) | 0.940 | 0.772 | -16.8 | [-18.8, -14.8] | 0.0000 | 0.0002 |
| C | SimCLR + logistic regression | 0.891 | 0.539 | -35.2 | [-37.1, -33.3] | 0.0000 | 0.0002 |
| C | ImageNet ResNet-18 + logistic regression | 0.947 | 0.539 | -40.8 | [-42.6, -39.1] | 0.0000 | 0.0002 |
| C | fine-tuned SimCLR ResNet-18 (CE) | 0.805 | 0.539 | -26.6 | [-33.0, -19.3] | 0.0000 | 0.0002 |
| C | fine-tuned ImageNet ResNet-18 (CE) | 0.940 | 0.539 | -40.1 | [-42.0, -38.2] | 0.0000 | 0.0002 |

## Mean per-class accuracy and confusion (rows = truth, cols = predicted; classes (1 x 1), c(6 x 2), (√13 x √13), HTR)

- A: per-class accuracy (1 x 1) 0.74, c(6 x 2) 0.94, (√13 x √13) 0.52, HTR 0.35
  mean confusion counts: [[11.81, 4.16, 0.0, 0.03], [0.0, 15.06, 0.94, 0.0], [0.16, 3.5, 7.34, 3.0], [5.16, 0.88, 0.44, 3.53]]
- B: per-class accuracy (1 x 1) 0.66, c(6 x 2) 0.92, (√13 x √13) 0.73, HTR 0.77
  mean confusion counts: [[10.53, 3.94, 0.12, 1.41], [0.0, 14.72, 1.28, 0.0], [0.0, 0.62, 10.25, 3.12], [1.09, 0.44, 0.75, 7.72]]
- C: per-class accuracy (1 x 1) 0.65, c(6 x 2) 1.00, (√13 x √13) 0.04, HTR 0.33
  mean confusion counts: [[10.34, 5.66, 0.0, 0.0], [0.0, 16.0, 0.0, 0.0], [0.41, 10.12, 0.5, 2.97], [3.59, 2.78, 0.31, 3.31]]

# Justin Classifier2 recipe, bank: 32 seeds (202..429), conditions ['B']

| condition | ideal accuracy mean (sd) | preference AUC mean (sd) | preference accuracy |
|---|---|---|---|
| B | 0.698 (0.062) | 0.875 (0.042) | 0.770 |

## Paired differences, ideal-image accuracy (points = x100)

| contrast | mean diff | 95% CI | seeds + / - | p (perm) | Holm p |
|---|---|---|---|---|---|

## Paired differences, preference AUC (points = x100)

| contrast | mean diff | 95% CI | seeds + / - | p (perm) | Holm p |
|---|---|---|---|---|---|

## Ideal-image accuracy vs existing classifiers on the same seeds/splits (paired by seed; points = x100)

| Justin cond | baseline | baseline mean | cond mean | diff | 95% CI | p | Holm p |
|---|---|---|---|---|---|---|---|
| B | SimCLR + logistic regression | 0.891 | 0.698 | -19.3 | [-21.6, -17.0] | 0.0000 | 0.0002 |
| B | ImageNet ResNet-18 + logistic regression | 0.947 | 0.698 | -24.9 | [-27.0, -22.7] | 0.0000 | 0.0002 |
| B | fine-tuned SimCLR ResNet-18 (CE) | 0.805 | 0.698 | -10.7 | [-17.7, -2.5] | 0.0122 | 0.0122 |
| B | fine-tuned ImageNet ResNet-18 (CE) | 0.940 | 0.698 | -24.2 | [-26.4, -21.9] | 0.0000 | 0.0002 |

## Mean per-class accuracy and confusion (rows = truth, cols = predicted; classes (1 x 1), c(6 x 2), (√13 x √13), HTR)

- B: per-class accuracy (1 x 1) 0.65, c(6 x 2) 0.92, (√13 x √13) 0.68, HTR 0.44
  mean confusion counts: [[10.34, 5.09, 0.16, 0.41], [0.0, 14.75, 1.25, 0.0], [0.03, 1.41, 9.56, 3.0], [2.69, 1.91, 0.97, 4.44]]

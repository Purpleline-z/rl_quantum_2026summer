# Active learning: Justin-original (30 ep) vs convergence-adjusted (300 ep), frozen encoder, 32 discovery seeds

Difference to Random = mean of the 5 Random replicates, paired by seed, points x100. 'AUBC' = difference of the ARITHMETIC MEAN of the six checkpoint values (10..60), not a trapezoid area. Holm over the 4 strategies.

## sequential, ideal-image accuracy

| strategy | 30 ep: budget-avg diff [95% CI] (Holm p) | 300 ep: budget-avg diff [95% CI] (Holm p) |
|---|---|---|
| Uncertainty | -3.7 [-4.9, -2.6] (0.000) | -2.3 [-3.4, -1.3] (0.001) |
| Core-set | -1.1 [-1.9, -0.4] (0.017) | +0.0 [-0.9, +0.9] (1.000) |
| Cluster-Margin | -2.3 [-3.5, -1.2] (0.002) | -1.5 [-2.6, -0.4] (0.045) |
| Fisher D-opt | +0.4 [-0.6, +1.5] (0.429) | +0.0 [-0.8, +0.8] (1.000) |

## sequential, preference AUC (decisive test pairs)

| strategy | 30 ep: budget-avg diff [95% CI] (Holm p) | 300 ep: budget-avg diff [95% CI] (Holm p) |
|---|---|---|
| Uncertainty | -0.6 [-1.3, +0.1] (0.393) | -1.3 [-2.2, -0.5] (0.015) |
| Core-set | +0.4 [-0.1, +1.0] (0.393) | +0.4 [-0.3, +1.0] (0.813) |
| Cluster-Margin | +0.5 [+0.1, +0.9] (0.087) | -0.4 [-1.1, +0.3] (0.813) |
| Fisher D-opt | +0.1 [-0.2, +0.5] (0.488) | +0.2 [-0.2, +0.7] (0.813) |

## sequential: absolute level (mean over seeds)

| run | metric | initial only | Random @10 | Random @60 |
|---|---|---|---|---|
| 30 ep (Justin original) | ideal_accuracy | 0.641 | 0.648 | 0.664 |
| 30 ep (Justin original) | test_decisive_auc | 0.893 | 0.898 | 0.910 |
| 300 ep (adjusted) | ideal_accuracy | 0.725 | 0.721 | 0.732 |
| 300 ep (adjusted) | test_decisive_auc | 0.897 | 0.910 | 0.928 |

## single, ideal-image accuracy

| strategy | 30 ep: budget-avg diff [95% CI] (Holm p) | 300 ep: budget-avg diff [95% CI] (Holm p) |
|---|---|---|
| Uncertainty | -4.3 [-5.5, -3.2] (0.000) | -3.1 [-4.4, -1.8] (0.000) |
| Core-set | -1.2 [-2.4, -0.2] (0.078) | -0.1 [-1.0, +0.8] (0.883) |
| Cluster-Margin | -4.2 [-5.2, -3.2] (0.000) | -2.9 [-4.0, -1.9] (0.000) |
| Fisher D-opt | +0.5 [-0.4, +1.6] (0.316) | +0.5 [-0.2, +1.3] (0.407) |

## single, preference AUC (decisive test pairs)

| strategy | 30 ep: budget-avg diff [95% CI] (Holm p) | 300 ep: budget-avg diff [95% CI] (Holm p) |
|---|---|---|
| Uncertainty | -0.4 [-1.1, +0.2] (0.457) | -2.0 [-3.0, -1.2] (0.001) |
| Core-set | +0.5 [-0.1, +1.0] (0.367) | +0.1 [-0.7, +0.9] (0.844) |
| Cluster-Margin | +0.3 [-0.2, +0.7] (0.457) | -0.8 [-1.5, -0.1] (0.099) |
| Fisher D-opt | +0.4 [+0.0, +0.7] (0.206) | +0.4 [-0.1, +0.9] (0.261) |

## single: absolute level (mean over seeds)

| run | metric | initial only | Random @10 | Random @60 |
|---|---|---|---|---|
| 30 ep (Justin original) | ideal_accuracy | 0.641 | 0.641 | 0.670 |
| 30 ep (Justin original) | test_decisive_auc | 0.893 | 0.899 | 0.912 |
| 300 ep (adjusted) | ideal_accuracy | 0.725 | 0.722 | 0.732 |
| 300 ep (adjusted) | test_decisive_auc | 0.897 | 0.909 | 0.931 |


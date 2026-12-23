# Frozen Justin Classifier2: 30 vs 100 vs 300 epochs, 32 discovery seeds

| cond | epochs | ideal acc | pref AUC | pref acc |
|---|---|---|---|---|
| A | 30 (Justin original) | 0.674 | 0.918 | 0.833 |
| A | 100 | 0.746 | 0.936 | 0.849 |
| A | 300 (adjusted) | 0.743 | 0.944 | 0.862 |
| B | 30 (Justin original) | 0.772 | 0.881 | 0.797 |
| B | 100 | 0.766 | 0.887 | 0.792 |
| B | 300 (adjusted) | 0.789 | 0.871 | 0.792 |
| C | 30 (Justin original) | 0.539 | 0.841 | 0.754 |
| C | 100 | 0.582 | 0.871 | 0.791 |
| C | 300 (adjusted) | 0.650 | 0.858 | 0.773 |

## Paired 300 - 30 (points x100, bootstrap 95% CI)

| cond | endpoint | diff | CI | seeds +/- |
|---|---|---|---|---|
| A | ideal acc | +6.9 | [+5.0, +8.7] | 28/3 |
| A | pref AUC | +2.6 | [+2.1, +3.1] | 30/1 |
| B | ideal acc | +1.7 | [+0.1, +3.4] | 17/9 |
| B | pref AUC | -1.0 | [-2.0, -0.1] | 14/17 |
| C | ideal acc | +11.2 | [+9.2, +13.2] | 32/0 |
| C | pref AUC | +1.7 | [+0.2, +3.4] | 21/11 |

## Final-epoch training loss (mean epoch loss, last 5 epochs; Justin's own logged loss)

| cond | 30 | 100 | 300 |
|---|---|---|---|
| A | 0.333 | 0.290 | 0.260 |
| B | 0.290 | 0.222 | 0.181 |
| C | 0.405 | 0.374 | 0.352 |

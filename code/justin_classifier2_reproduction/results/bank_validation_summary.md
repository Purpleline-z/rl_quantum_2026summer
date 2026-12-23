# Augmentation-bank (K=32) validation vs exact per-draw live augmentation

Frozen encoder (BatchNorm eval), condition-A rows, Justin's original 30-epoch recipe, dev seeds only. Each method trained with two training seeds (s, s+1000). `diag` = loss on a fixed set of 200 training-only samples (same sampler RNG for both methods; images are cached views for bank, freshly augmented pixels for live). `enc change` = max |param/buffer - checkpoint| over the whole encoder incl. BatchNorm running stats.

| seed | method | head seed | ideal acc | pref AUC | pref acc | mean loss last 5 ep | diag loss (0.6/0.25/0.15 weighted) | diag pair/ideal/bad | enc change |
|---|---|---|---|---|---|---|---|---|---|
| 42 | bank | 42 | 0.625 | 0.912 | 0.843 | 0.341 | 0.306 | 0.223/0.482/0.340 | None |
| 42 | bank | 1042 | 0.625 | 0.920 | 0.843 | 0.337 | 0.316 | 0.228/0.502/0.361 | None |
| 42 | live | 42 | 0.625 | 0.914 | 0.843 | 0.342 | 0.311 | 0.230/0.486/0.342 | 0.0 |
| 42 | live | 1042 | 0.625 | 0.917 | 0.843 | 0.346 | 0.310 | 0.229/0.486/0.338 | 0.0 |
| 79 | bank | 79 | 0.821 | 0.913 | 0.796 | 0.335 | 0.400 | 0.306/0.651/0.361 | None |
| 79 | bank | 1079 | 0.857 | 0.925 | 0.816 | 0.323 | 0.398 | 0.313/0.632/0.349 | None |
| 79 | live | 79 | 0.821 | 0.918 | 0.776 | 0.335 | 0.382 | 0.292/0.611/0.361 | 0.0 |
| 79 | live | 1079 | 0.875 | 0.920 | 0.837 | 0.332 | 0.388 | 0.299/0.630/0.344 | 0.0 |
| 123 | bank | 123 | 0.786 | 0.939 | 0.827 | 0.339 | 0.334 | 0.339/0.306/0.362 | None |
| 123 | bank | 1123 | 0.750 | 0.953 | 0.827 | 0.352 | 0.318 | 0.334/0.275/0.329 | None |
| 123 | live | 123 | 0.768 | 0.924 | 0.788 | 0.337 | 0.338 | 0.340/0.300/0.395 | 0.0 |
| 123 | live | 1123 | 0.750 | 0.950 | 0.827 | 0.344 | 0.325 | 0.334/0.277/0.368 | 0.0 |

## Differences (bank - live) vs training-seed difference within one method (same data, same recipe; |head s - head s+1000|)

| seed | metric | bank-live (mean over the 2 training seeds) | bank-live (head s) | bank-live (head s+1000) | bank: head s vs s+1000 | live: head s vs s+1000 |
|---|---|---|---|---|---|---|
| 42 | ideal acc | +0.0000 | +0.0000 | +0.0000 | +0.0000 | +0.0000 |
| 42 | pref AUC | +0.0008 | -0.0015 | +0.0031 | -0.0077 | -0.0031 |
| 42 | train loss last 5 ep | -0.0051 | -0.0011 | -0.0091 | +0.0047 | -0.0033 |
| 42 | diag loss | +0.0005 | -0.0051 | +0.0061 | -0.0105 | +0.0007 |
| 79 | ideal acc | -0.0089 | +0.0000 | -0.0179 | -0.0357 | -0.0536 |
| 79 | pref AUC | +0.0000 | -0.0050 | +0.0050 | -0.0117 | -0.0017 |
| 79 | train loss last 5 ep | -0.0046 | -0.0002 | -0.0091 | +0.0116 | +0.0027 |
| 79 | diag loss | +0.0139 | +0.0181 | +0.0097 | +0.0024 | -0.0061 |
| 123 | ideal acc | +0.0089 | +0.0179 | +0.0000 | +0.0357 | +0.0179 |
| 123 | pref AUC | +0.0091 | +0.0152 | +0.0030 | -0.0136 | -0.0258 |
| 123 | train loss last 5 ep | +0.0051 | +0.0018 | +0.0084 | -0.0135 | -0.0070 |
| 123 | diag loss | -0.0052 | -0.0039 | -0.0064 | +0.0157 | +0.0133 |

## Across seeds

| metric | mean(bank-live) | min..max of the per-seed bank-live | mean absolute within-method training-seed difference |
|---|---|---|---|
| acc | -0.0000 | -0.0089..+0.0089 | 0.0238 |
| auc | +0.0033 | +0.0000..+0.0091 | 0.0106 |
| loss_last5 | -0.0016 | -0.0051..+0.0051 | 0.0071 |
| d_w | +0.0031 | -0.0052..+0.0139 | 0.0081 |

## Per-image prediction agreement (56 test images)

| seed | bank vs live, same training seed | bank vs bank (two seeds) | live vs live (two seeds) |
|---|---|---|---|
| 42 | 0.982 / 0.982 | 1.000 | 1.000 |
| 79 | 1.000 / 0.911 | 0.821 | 0.911 |
| 123 | 0.946 / 0.964 | 0.857 | 0.875 |

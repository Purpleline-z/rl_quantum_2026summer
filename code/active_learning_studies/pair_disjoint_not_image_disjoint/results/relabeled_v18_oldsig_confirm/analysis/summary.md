# Relabeled-data main study: analysis

Complete seeds: 16 (414..429).  Budget = acquired judgments beyond the 10 initial groups; rounds of 10.


## ideal_accuracy: mean (95% CI half-width) by budget

budget                                 0            10           20           30           40           50           60
family                                                                                                                 
cluster_quota_uncertainty_lf          NaN  0.876±0.019  0.876±0.018  0.882±0.016  0.884±0.017  0.884±0.016  0.874±0.018
dpp_pairs                             NaN  0.871±0.022  0.871±0.025  0.873±0.022  0.873±0.023  0.877±0.027  0.869±0.024
ensemble_bald                         NaN  0.873±0.021  0.864±0.024  0.872±0.023  0.878±0.018  0.877±0.026  0.878±0.020
initial_only                  0.865±0.028          NaN          NaN          NaN          NaN          NaN          NaN
random                                NaN  0.863±0.023  0.867±0.022  0.876±0.018  0.872±0.017  0.865±0.018  0.866±0.019

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                             10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                          
cluster_quota_uncertainty_lf  +1.3 [-0.1,+2.9] p=1.00  +0.9 [-0.7,+2.4] p=1.00  +0.6 [-0.8,+2.0] p=1.00  +1.2 [-0.3,+2.7] p=1.00  +1.9 [+0.1,+3.6] p=1.00  +0.8 [-0.7,+2.2] p=1.00
dpp_pairs                     +0.8 [-0.7,+2.3] p=1.00  +0.3 [-2.0,+2.7] p=1.00  -0.3 [-1.6,+0.9] p=1.00  +0.1 [-1.5,+1.7] p=1.00  +1.2 [-0.8,+3.0] p=1.00  +0.4 [-1.2,+1.9] p=1.00
ensemble_bald                 +1.0 [-0.2,+2.5] p=1.00  -0.3 [-1.9,+1.2] p=1.00  -0.4 [-2.1,+1.1] p=1.00  +0.7 [-0.3,+1.7] p=1.00  +1.2 [-0.9,+3.2] p=1.00  +1.3 [+0.1,+2.7] p=1.00

## test_decisive_auc: mean (95% CI half-width) by budget

budget                                 0            10           20           30           40           50           60
family                                                                                                                 
cluster_quota_uncertainty_lf          NaN  0.896±0.017  0.902±0.022  0.903±0.027  0.910±0.025  0.917±0.023  0.916±0.025
dpp_pairs                             NaN  0.886±0.027  0.898±0.022  0.893±0.025  0.902±0.022  0.910±0.019  0.911±0.018
ensemble_bald                         NaN  0.899±0.025  0.895±0.026  0.892±0.028  0.894±0.024  0.886±0.028  0.891±0.027
initial_only                  0.882±0.023          NaN          NaN          NaN          NaN          NaN          NaN
random                                NaN  0.886±0.027  0.893±0.023  0.894±0.022  0.889±0.025  0.888±0.020  0.893±0.018

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                             10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                          
cluster_quota_uncertainty_lf  +0.9 [-0.5,+2.5] p=1.00  +0.9 [-0.5,+2.4] p=1.00  +0.9 [-0.6,+2.5] p=1.00  +2.1 [+0.8,+3.5] p=0.18  +2.9 [+1.4,+4.5] p=0.05  +2.3 [+0.7,+4.1] p=0.34
dpp_pairs                     -0.0 [-2.0,+1.6] p=1.00  +0.5 [-1.1,+1.9] p=1.00  -0.1 [-2.2,+1.9] p=1.00  +1.3 [-0.7,+3.3] p=1.00  +2.2 [+0.5,+3.9] p=0.44  +1.8 [+0.1,+3.7] p=1.00
ensemble_bald                 +1.3 [+0.0,+2.6] p=1.00  +0.1 [-1.2,+1.6] p=1.00  -0.2 [-2.2,+1.8] p=1.00  +0.5 [-1.6,+2.6] p=1.00  -0.2 [-2.1,+1.8] p=1.00  -0.2 [-2.0,+1.6] p=1.00

## Labels saved vs Random (share of judgments; Random's mean at 40 / 60 is the target)

              metric                      strategy  aubc_diff_vs_random  aubc_lo  aubc_hi  aubc_p  saved_vs_random_at_40  saved_vs_random_at_60  saved_40_lo  saved_60_lo  saved_40_hi  saved_60_hi  saved_40_share_unreachable  saved_60_share_unreachable  aubc_p_holm
0     ideal_accuracy  cluster_quota_uncertainty_lf                0.011    0.000    0.022   0.063                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        0.190
1     ideal_accuracy                     dpp_pairs                0.004   -0.007    0.015   0.479                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        0.504
2     ideal_accuracy                 ensemble_bald                0.006   -0.003    0.015   0.252                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        0.504
3  test_decisive_auc  cluster_quota_uncertainty_lf                0.017    0.006    0.028   0.009                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        0.028
4  test_decisive_auc                     dpp_pairs                0.009   -0.008    0.025   0.299                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        0.598
5  test_decisive_auc                 ensemble_bald                0.002   -0.013    0.017   0.772                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        0.772

## Sanity: Random replicate 1 minus Random replicate 0 (should be ~0; p uncorrected)

           metric  budget  diff_vs_random      p
   ideal_accuracy      10         -0.0045 0.6379
   ideal_accuracy      20          0.0067 0.5252
   ideal_accuracy      30          0.0022 0.8291
   ideal_accuracy      40          0.0067 0.6033
   ideal_accuracy      50          0.0022 0.8503
   ideal_accuracy      60          0.0056 0.6957
test_decisive_auc      10          0.0056 0.5801
test_decisive_auc      20         -0.0060 0.6019
test_decisive_auc      30         -0.0033 0.7960
test_decisive_auc      40         -0.0036 0.7875
test_decisive_auc      50          0.0101 0.4065
test_decisive_auc      60         -0.0074 0.4679

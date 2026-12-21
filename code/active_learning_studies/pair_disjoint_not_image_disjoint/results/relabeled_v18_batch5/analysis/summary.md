# Relabeled-data main study: analysis

Complete seeds: 12 (202..411).  Budget = acquired judgments beyond the 10 initial groups; rounds of 10.


## ideal_accuracy: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.853±0.026  0.851±0.029  0.860±0.017  0.872±0.019  0.868±0.016  0.859±0.018
core_set                         NaN  0.853±0.023  0.866±0.017  0.857±0.026  0.841±0.035  0.859±0.026  0.868±0.025
fisher_dopt                      NaN  0.848±0.019  0.853±0.029  0.850±0.023  0.845±0.023  0.845±0.030  0.862±0.034
initial_only             0.844±0.019          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.847±0.021  0.843±0.018  0.856±0.020  0.847±0.021  0.848±0.020  0.842±0.025
uncertainty                      NaN  0.841±0.026  0.851±0.020  0.866±0.024  0.856±0.023  0.859±0.021  0.868±0.024

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  +0.6 [-1.3,+2.4] p=1.00  +0.8 [-1.4,+2.6] p=1.00  +0.4 [-1.0,+1.8] p=1.00  +2.5 [+0.6,+4.1] p=0.57  +1.9 [+0.5,+3.5] p=0.72  +1.7 [+0.1,+3.3] p=1.00
core_set                 +0.6 [-1.5,+2.7] p=1.00  +2.3 [+0.4,+4.2] p=0.89  +0.1 [-1.9,+2.2] p=1.00  -0.7 [-3.6,+1.8] p=1.00  +1.0 [-1.0,+3.1] p=1.00  +2.6 [+0.6,+4.9] p=0.87
fisher_dopt              +0.1 [-2.1,+2.2] p=1.00  +1.0 [-2.5,+3.6] p=1.00  -0.6 [-3.1,+1.9] p=1.00  -0.2 [-2.2,+2.4] p=1.00  -0.3 [-2.7,+2.0] p=1.00  +2.0 [-0.6,+4.4] p=1.00
uncertainty              -0.6 [-3.1,+1.9] p=1.00  +0.8 [-0.8,+2.3] p=1.00  +1.0 [-0.6,+2.7] p=1.00  +0.8 [-1.3,+2.8] p=1.00  +1.0 [-1.0,+2.8] p=1.00  +2.6 [+1.0,+4.6] p=0.50

## test_decisive_auc: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.909±0.032  0.924±0.029  0.929±0.031  0.930±0.030  0.934±0.030  0.939±0.030
core_set                         NaN  0.917±0.036  0.917±0.031  0.922±0.028  0.923±0.032  0.923±0.033  0.922±0.035
fisher_dopt                      NaN  0.922±0.027  0.923±0.027  0.922±0.030  0.925±0.029  0.929±0.028  0.930±0.032
initial_only             0.907±0.032          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.915±0.026  0.918±0.025  0.924±0.025  0.923±0.027  0.922±0.026  0.923±0.026
uncertainty                      NaN  0.915±0.027  0.914±0.029  0.922±0.030  0.915±0.038  0.924±0.036  0.931±0.034

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  -0.6 [-2.1,+0.8] p=1.00  +0.6 [-1.2,+2.3] p=1.00  +0.5 [-1.0,+1.8] p=1.00  +0.7 [-0.2,+1.7] p=1.00  +1.1 [-0.1,+2.5] p=1.00  +1.6 [+0.2,+3.1] p=1.00
core_set                 +0.2 [-1.2,+1.6] p=1.00  -0.0 [-1.8,+1.8] p=1.00  -0.2 [-1.2,+0.8] p=1.00  +0.0 [-1.3,+1.3] p=1.00  +0.1 [-1.9,+2.4] p=1.00  -0.2 [-2.6,+1.7] p=1.00
fisher_dopt              +0.7 [-0.6,+1.7] p=1.00  +0.5 [-0.9,+1.9] p=1.00  -0.2 [-1.5,+1.1] p=1.00  +0.2 [-0.7,+1.4] p=1.00  +0.7 [-0.6,+2.3] p=1.00  +0.7 [-0.5,+2.0] p=1.00
uncertainty              +0.0 [-1.3,+1.5] p=1.00  -0.3 [-2.0,+1.2] p=1.00  -0.2 [-1.2,+0.9] p=1.00  -0.8 [-2.2,+0.4] p=1.00  +0.1 [-1.5,+1.4] p=1.00  +0.8 [-0.5,+1.9] p=1.00

## Labels saved vs Random (share of judgments; Random's mean at 40 / 60 is the target)

              metric                 strategy  aubc_diff_vs_random  aubc_lo  aubc_hi  aubc_p  saved_vs_random_at_40  saved_vs_random_at_60  saved_40_lo  saved_60_lo  saved_40_hi  saved_60_hi  saved_40_share_unreachable  saved_60_share_unreachable  aubc_p_holm
0     ideal_accuracy              uncertainty                0.010    0.004    0.014   0.006                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        0.022
1     ideal_accuracy                 core_set                0.010   -0.001    0.021   0.115                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        0.230
2     ideal_accuracy  cluster_margin_pairwise                0.013    0.004    0.022   0.018                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        0.055
3     ideal_accuracy              fisher_dopt                0.003   -0.016    0.021   0.740                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        0.740
4  test_decisive_auc              uncertainty               -0.001   -0.010    0.008   0.902                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        1.000
5  test_decisive_auc                 core_set               -0.000   -0.010    0.009   0.980                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        1.000
6  test_decisive_auc  cluster_margin_pairwise                0.007   -0.003    0.017   0.230                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        0.922
7  test_decisive_auc              fisher_dopt                0.004   -0.004    0.015   0.410                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        1.000

## Sanity: Random replicate 1 minus Random replicate 0 (should be ~0; p uncorrected)

           metric  budget  diff_vs_random      p
   ideal_accuracy      10          0.0208 0.0187
   ideal_accuracy      20         -0.0015 0.9292
   ideal_accuracy      30         -0.0030 0.7723
   ideal_accuracy      40         -0.0253 0.0794
   ideal_accuracy      50         -0.0060 0.6817
   ideal_accuracy      60          0.0015 0.8936
test_decisive_auc      10         -0.0102 0.3933
test_decisive_auc      20         -0.0192 0.1306
test_decisive_auc      30         -0.0078 0.3392
test_decisive_auc      40         -0.0009 0.9262
test_decisive_auc      50          0.0056 0.3339
test_decisive_auc      60         -0.0002 0.9798

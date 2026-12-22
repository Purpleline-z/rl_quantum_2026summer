# Relabeled-data main study: analysis

Complete seeds: 16 (202..413).  Budget = acquired judgments beyond the 10 initial groups; rounds of 10.


## ideal_accuracy: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.857±0.020  0.854±0.020  0.854±0.024  0.864±0.022  0.849±0.025  0.854±0.017
core_set                         NaN  0.847±0.019  0.860±0.023  0.862±0.023  0.853±0.021  0.859±0.021  0.856±0.024
fisher_dopt                      NaN  0.858±0.025  0.868±0.016  0.862±0.021  0.867±0.017  0.873±0.017  0.876±0.017
initial_only             0.854±0.021          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.860±0.018  0.852±0.019  0.861±0.020  0.860±0.016  0.861±0.014  0.853±0.015
uncertainty                      NaN  0.863±0.018  0.864±0.023  0.858±0.019  0.858±0.025  0.854±0.021  0.862±0.023

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  -0.3 [-2.4,+1.9] p=1.00  +0.2 [-1.3,+1.7] p=1.00  -0.7 [-1.9,+0.5] p=1.00  +0.3 [-1.8,+2.4] p=1.00  -1.2 [-3.3,+0.9] p=1.00  +0.1 [-1.6,+1.7] p=1.00
core_set                 -1.3 [-3.2,+0.7] p=1.00  +0.8 [-0.8,+2.3] p=1.00  +0.1 [-2.1,+2.4] p=1.00  -0.8 [-2.2,+0.6] p=1.00  -0.2 [-1.7,+1.3] p=1.00  +0.3 [-1.4,+1.8] p=1.00
fisher_dopt              -0.2 [-2.3,+1.9] p=1.00  +1.6 [+0.1,+3.1] p=1.00  +0.1 [-2.3,+2.2] p=1.00  +0.7 [-0.8,+2.2] p=1.00  +1.2 [-0.4,+2.8] p=1.00  +2.3 [+0.9,+3.6] p=0.12
uncertainty              +0.3 [-0.6,+1.3] p=1.00  +1.2 [-0.3,+2.7] p=1.00  -0.3 [-1.8,+1.3] p=1.00  -0.2 [-2.6,+1.9] p=1.00  -0.7 [-2.5,+0.9] p=1.00  +0.8 [-0.9,+2.5] p=1.00

## test_decisive_auc: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.905±0.028  0.910±0.027  0.909±0.024  0.903±0.023  0.910±0.020  0.920±0.019
core_set                         NaN  0.902±0.020  0.893±0.025  0.901±0.020  0.903±0.027  0.902±0.025  0.909±0.021
fisher_dopt                      NaN  0.915±0.023  0.924±0.023  0.920±0.024  0.921±0.023  0.919±0.023  0.920±0.022
initial_only             0.911±0.021          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.915±0.021  0.911±0.019  0.908±0.018  0.912±0.017  0.913±0.018  0.912±0.019
uncertainty                      NaN  0.910±0.020  0.905±0.023  0.913±0.019  0.917±0.019  0.911±0.023  0.916±0.024

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  -0.9 [-2.8,+0.6] p=1.00  -0.1 [-2.2,+1.7] p=1.00  +0.0 [-1.6,+1.6] p=1.00  -0.9 [-2.4,+0.4] p=1.00  -0.3 [-1.5,+0.8] p=1.00  +0.8 [-0.3,+1.9] p=1.00
core_set                 -1.3 [-2.9,+0.1] p=1.00  -1.8 [-3.6,-0.0] p=1.00  -0.8 [-2.2,+0.5] p=1.00  -0.9 [-2.8,+0.9] p=1.00  -1.2 [-3.2,+0.9] p=1.00  -0.3 [-1.9,+1.4] p=1.00
fisher_dopt              +0.0 [-1.0,+1.1] p=1.00  +1.2 [-0.2,+2.6] p=1.00  +1.1 [-0.3,+2.4] p=1.00  +0.9 [-0.2,+1.9] p=1.00  +0.6 [-0.4,+1.6] p=1.00  +0.8 [-0.1,+1.7] p=1.00
uncertainty              -0.5 [-1.5,+0.4] p=1.00  -0.6 [-2.2,+0.8] p=1.00  +0.5 [-0.4,+1.4] p=1.00  +0.5 [-0.6,+1.5] p=1.00  -0.3 [-1.8,+1.2] p=1.00  +0.3 [-1.0,+1.7] p=1.00

## Labels saved vs Random (share of judgments; Random's mean at 40 / 60 is the target)

              metric                 strategy  aubc_diff_vs_random  aubc_lo  aubc_hi  aubc_p  saved_vs_random_at_40  saved_vs_random_at_60  saved_40_lo  saved_60_lo  saved_40_hi  saved_60_hi  saved_40_share_unreachable  saved_60_share_unreachable  aubc_p_holm
0     ideal_accuracy              uncertainty                0.002   -0.009    0.011   0.744                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        1.000
1     ideal_accuracy                 core_set               -0.002   -0.010    0.006   0.680                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        1.000
2     ideal_accuracy  cluster_margin_pairwise               -0.003   -0.011    0.006   0.543                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        1.000
3     ideal_accuracy              fisher_dopt                0.009    0.000    0.019   0.082                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        0.326
4  test_decisive_auc              uncertainty               -0.000   -0.010    0.009   0.974                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        1.000
5  test_decisive_auc                 core_set               -0.011   -0.024    0.003   0.175                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        0.524
6  test_decisive_auc  cluster_margin_pairwise               -0.002   -0.014    0.008   0.684                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        1.000
7  test_decisive_auc              fisher_dopt                0.008   -0.001    0.016   0.126                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        0.504

## Sanity: Random replicate 1 minus Random replicate 0 (should be ~0; p uncorrected)

           metric  budget  diff_vs_random      p
   ideal_accuracy      10          0.0033 0.7341
   ideal_accuracy      20          0.0145 0.1086
   ideal_accuracy      30          0.0190 0.0978
   ideal_accuracy      40          0.0112 0.2834
   ideal_accuracy      50          0.0123 0.2563
   ideal_accuracy      60         -0.0033 0.8160
test_decisive_auc      10          0.0062 0.3753
test_decisive_auc      20          0.0167 0.1072
test_decisive_auc      30          0.0030 0.7663
test_decisive_auc      40         -0.0024 0.8055
test_decisive_auc      50          0.0142 0.0986
test_decisive_auc      60          0.0151 0.1214

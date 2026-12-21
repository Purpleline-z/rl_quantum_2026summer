# Relabeled-data main study: analysis

Complete seeds: 16 (202..413).  Budget = acquired judgments beyond the 10 initial groups; rounds of 10.


## ideal_accuracy: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.858±0.018  0.869±0.017  0.863±0.019  0.872±0.017  0.875±0.019  0.868±0.018
core_set                         NaN  0.874±0.015  0.873±0.013  0.863±0.020  0.859±0.019  0.866±0.024  0.874±0.020
fisher_dopt                      NaN  0.875±0.018  0.874±0.019  0.869±0.017  0.879±0.018  0.868±0.020  0.862±0.019
initial_only             0.868±0.020          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.872±0.018  0.868±0.017  0.871±0.014  0.881±0.021  0.876±0.016  0.876±0.021
uncertainty                      NaN  0.873±0.016  0.868±0.020  0.879±0.016  0.885±0.021  0.878±0.017  0.872±0.023

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  -1.4 [-3.0,+0.3] p=1.00  +0.1 [-0.8,+1.0] p=1.00  -0.8 [-1.9,+0.4] p=1.00  -0.9 [-2.3,+0.7] p=1.00  -0.1 [-1.2,+1.0] p=1.00  -0.7 [-2.2,+0.6] p=1.00
core_set                 +0.2 [-1.5,+2.0] p=1.00  +0.4 [-0.8,+1.7] p=1.00  -0.8 [-2.3,+0.7] p=1.00  -2.2 [-4.3,-0.1] p=1.00  -0.9 [-3.8,+0.9] p=1.00  -0.2 [-2.2,+1.6] p=1.00
fisher_dopt              +0.3 [-1.0,+1.5] p=1.00  +0.6 [-0.7,+1.8] p=1.00  -0.1 [-1.5,+1.5] p=1.00  -0.2 [-1.4,+1.2] p=1.00  -0.7 [-2.0,+0.7] p=1.00  -1.4 [-3.4,+0.4] p=1.00
uncertainty              +0.1 [-1.0,+1.1] p=1.00  +0.0 [-1.3,+1.2] p=1.00  +0.9 [-0.4,+2.3] p=1.00  +0.4 [-0.8,+1.6] p=1.00  +0.3 [-1.3,+2.0] p=1.00  -0.4 [-1.6,+0.6] p=1.00

## test_decisive_auc: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.912±0.029  0.920±0.026  0.928±0.025  0.930±0.022  0.933±0.023  0.931±0.025
core_set                         NaN  0.910±0.030  0.913±0.032  0.913±0.028  0.920±0.028  0.918±0.028  0.912±0.027
fisher_dopt                      NaN  0.912±0.027  0.918±0.030  0.926±0.028  0.923±0.028  0.927±0.025  0.925±0.028
initial_only             0.905±0.029          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.900±0.022  0.908±0.022  0.913±0.022  0.917±0.024  0.919±0.023  0.917±0.024
uncertainty                      NaN  0.906±0.030  0.909±0.025  0.917±0.023  0.918±0.028  0.926±0.027  0.929±0.027

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  +1.3 [+0.4,+2.1] p=0.29  +1.2 [+0.5,+2.0] p=0.22  +1.5 [+0.7,+2.3] p=0.09  +1.3 [+0.2,+2.3] p=0.67  +1.4 [+0.4,+2.4] p=0.45  +1.4 [+0.7,+2.3] p=0.09
core_set                 +1.0 [-0.4,+2.2] p=1.00  +0.5 [-1.2,+1.9] p=1.00  +0.1 [-1.4,+1.3] p=1.00  +0.3 [-1.7,+1.9] p=1.00  -0.2 [-2.3,+1.3] p=1.00  -0.4 [-2.5,+1.3] p=1.00
fisher_dopt              +1.3 [+0.1,+2.4] p=1.00  +1.0 [-0.3,+2.2] p=1.00  +1.3 [-0.1,+2.8] p=1.00  +0.5 [-0.7,+1.6] p=1.00  +0.8 [-0.5,+2.0] p=1.00  +0.8 [-0.9,+2.4] p=1.00
uncertainty              +0.6 [-0.5,+1.7] p=1.00  +0.1 [-0.8,+0.9] p=1.00  +0.5 [-0.4,+1.2] p=1.00  +0.1 [-0.9,+1.1] p=1.00  +0.7 [-0.3,+1.7] p=1.00  +1.3 [+0.2,+2.3] p=0.67

## Labels saved vs Random (share of judgments; Random's mean at 40 / 60 is the target)

              metric                 strategy  aubc_diff_vs_random  aubc_lo  aubc_hi  aubc_p  saved_vs_random_at_40  saved_vs_random_at_60  saved_40_lo  saved_60_lo  saved_40_hi  saved_60_hi  saved_40_share_unreachable  saved_60_share_unreachable  aubc_p_holm
0     ideal_accuracy              uncertainty                0.002   -0.004    0.009   0.556                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000        1.000
1     ideal_accuracy                 core_set               -0.006   -0.015    0.002   0.226                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000        0.679
2     ideal_accuracy  cluster_margin_pairwise               -0.006   -0.012   -0.000   0.063                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000        0.252
3     ideal_accuracy              fisher_dopt               -0.003   -0.012    0.006   0.590                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000        1.000
4  test_decisive_auc              uncertainty                0.006   -0.002    0.012   0.142                  0.256                  0.511       -0.215        0.186         0.75        0.833                       0.000                       0.005        0.312
5  test_decisive_auc                 core_set                0.002   -0.014    0.015   0.781                  0.111                  0.416        0.019        0.344         0.75        0.833                       0.312                       0.316        0.781
6  test_decisive_auc  cluster_margin_pairwise                0.013    0.007    0.020   0.001                  0.586                  0.732        0.155        0.411         0.75        0.833                       0.000                       0.000        0.004
7  test_decisive_auc              fisher_dopt                0.010   -0.002    0.019   0.104                  0.533                  0.699       -0.130        0.223         0.75        0.833                       0.027                       0.045        0.312

## Sanity: Random replicate 1 minus Random replicate 0 (should be ~0; p uncorrected)

           metric  budget  diff_vs_random      p
   ideal_accuracy      10          0.0011 0.9074
   ideal_accuracy      20         -0.0067 0.3936
   ideal_accuracy      30          0.0134 0.2420
   ideal_accuracy      40         -0.0056 0.5326
   ideal_accuracy      50         -0.0078 0.4304
   ideal_accuracy      60         -0.0033 0.7534
test_decisive_auc      10          0.0027 0.7767
test_decisive_auc      20         -0.0066 0.5310
test_decisive_auc      30         -0.0072 0.3733
test_decisive_auc      40          0.0031 0.6648
test_decisive_auc      50          0.0047 0.4580
test_decisive_auc      60         -0.0065 0.1920

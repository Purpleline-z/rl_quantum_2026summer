# Relabeled-data main study: analysis

Complete seeds: 32 (430..461).  Budget = acquired judgments beyond the 10 initial groups; rounds of 10.


## ideal_accuracy: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.864±0.014  0.872±0.014  0.869±0.014  0.870±0.015  0.872±0.013  0.864±0.015
core_set                         NaN  0.865±0.015  0.870±0.012  0.867±0.014  0.868±0.015  0.864±0.018  0.871±0.013
fisher_dopt                      NaN  0.870±0.015  0.877±0.017  0.877±0.013  0.885±0.013  0.871±0.017  0.881±0.014
initial_only             0.868±0.016          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.867±0.013  0.868±0.011  0.870±0.011  0.873±0.012  0.872±0.012  0.868±0.012
uncertainty                      NaN  0.867±0.014  0.874±0.012  0.876±0.012  0.868±0.014  0.874±0.013  0.877±0.014

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  -0.2 [-1.4,+0.8] p=1.00  +0.4 [-0.6,+1.3] p=1.00  -0.1 [-0.8,+0.6] p=1.00  -0.3 [-1.2,+0.7] p=1.00  -0.0 [-1.0,+1.0] p=1.00  -0.4 [-1.8,+1.0] p=1.00
core_set                 -0.2 [-0.9,+0.5] p=1.00  +0.2 [-0.7,+1.0] p=1.00  -0.4 [-1.5,+0.7] p=1.00  -0.4 [-1.5,+0.7] p=1.00  -0.8 [-2.3,+0.6] p=1.00  +0.3 [-0.8,+1.5] p=1.00
fisher_dopt              +0.3 [-0.6,+1.2] p=1.00  +0.9 [-0.3,+2.1] p=1.00  +0.7 [-0.3,+1.7] p=1.00  +1.3 [+0.2,+2.2] p=0.52  -0.2 [-1.2,+0.9] p=1.00  +1.3 [+0.1,+2.3] p=0.93
uncertainty              +0.0 [-0.9,+0.9] p=1.00  +0.6 [-0.6,+1.8] p=1.00  +0.5 [-0.3,+1.3] p=1.00  -0.5 [-1.6,+0.6] p=1.00  +0.2 [-1.1,+1.3] p=1.00  +0.9 [-0.2,+2.0] p=1.00

## test_decisive_auc: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.912±0.016  0.915±0.014  0.919±0.013  0.922±0.013  0.926±0.013  0.928±0.013
core_set                         NaN  0.901±0.017  0.889±0.019  0.890±0.017  0.893±0.016  0.898±0.017  0.892±0.017
fisher_dopt                      NaN  0.913±0.017  0.919±0.016  0.920±0.015  0.923±0.017  0.925±0.016  0.928±0.015
initial_only             0.899±0.018          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.905±0.014  0.905±0.015  0.910±0.013  0.911±0.013  0.913±0.012  0.911±0.012
uncertainty                      NaN  0.909±0.015  0.914±0.016  0.918±0.015  0.920±0.015  0.922±0.015  0.922±0.016

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  +0.7 [-0.2,+1.5] p=0.69  +1.0 [+0.1,+2.0] p=0.57  +0.9 [-0.1,+2.0] p=0.69  +1.1 [-0.0,+2.3] p=0.65  +1.4 [+0.3,+2.4] p=0.34  +1.7 [+0.7,+2.7] p=0.06
core_set                 -0.4 [-1.2,+0.4] p=0.69  -1.6 [-2.8,-0.4] p=0.25  -2.0 [-3.2,-0.7] p=0.14  -1.7 [-3.1,-0.4] p=0.36  -1.5 [-2.8,-0.2] p=0.57  -1.9 [-3.4,-0.5] p=0.25
fisher_dopt              +0.8 [-0.2,+1.6] p=0.69  +1.4 [+0.5,+2.3] p=0.18  +1.0 [+0.1,+1.8] p=0.57  +1.3 [+0.1,+2.3] p=0.57  +1.2 [-0.0,+2.1] p=0.57  +1.7 [+0.8,+2.5] p=0.02
uncertainty              +0.4 [-0.4,+1.2] p=0.69  +0.9 [+0.0,+1.8] p=0.57  +0.7 [-0.1,+1.6] p=0.69  +0.9 [-0.2,+1.9] p=0.69  +0.9 [-0.0,+1.8] p=0.60  +1.1 [+0.2,+2.1] p=0.47

## Labels saved vs Random (share of judgments; Random's mean at 40 / 60 is the target)

              metric                 strategy  aubc_diff_vs_random  aubc_lo  aubc_hi  aubc_p  saved_vs_random_at_40  saved_vs_random_at_60  saved_40_lo  saved_60_lo  saved_40_hi  saved_60_hi  saved_40_share_unreachable  saved_60_share_unreachable  aubc_p_holm
0     ideal_accuracy              uncertainty                0.003   -0.003    0.009   0.335                  0.550                    NaN       -0.398          NaN         0.75          NaN                       0.054                         1.0        1.000
1     ideal_accuracy                 core_set               -0.002   -0.009    0.005   0.567                    NaN                    NaN       -0.488          NaN         0.75          NaN                       0.384                         1.0        1.000
2     ideal_accuracy  cluster_margin_pairwise               -0.001   -0.006    0.005   0.731                    NaN                    NaN       -0.236          NaN         0.75          NaN                       0.246                         1.0        1.000
3     ideal_accuracy              fisher_dopt                0.007    0.001    0.013   0.025                  0.662                    NaN        0.214          NaN         0.75          NaN                       0.002                         1.0        0.102
4  test_decisive_auc              uncertainty                0.008    0.001    0.016   0.041                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                         1.0        0.043
5  test_decisive_auc                 core_set               -0.015   -0.025   -0.005   0.005                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                         1.0        0.021
6  test_decisive_auc  cluster_margin_pairwise                0.011    0.003    0.021   0.022                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                         1.0        0.043
7  test_decisive_auc              fisher_dopt                0.012    0.004    0.020   0.006                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                         1.0        0.021

## Sanity: Random replicate 1 minus Random replicate 0 (should be ~0; p uncorrected)

           metric  budget  diff_vs_random      p
   ideal_accuracy      10          0.0033 0.5888
   ideal_accuracy      20         -0.0112 0.1775
   ideal_accuracy      30         -0.0017 0.7864
   ideal_accuracy      40         -0.0156 0.0314
   ideal_accuracy      50         -0.0050 0.2995
   ideal_accuracy      60         -0.0128 0.1358
test_decisive_auc      10         -0.0049 0.5296
test_decisive_auc      20         -0.0058 0.4941
test_decisive_auc      30          0.0014 0.8453
test_decisive_auc      40          0.0040 0.6691
test_decisive_auc      50         -0.0026 0.7723
test_decisive_auc      60         -0.0001 0.9946

# Relabeled-data main study: analysis

Complete seeds: 32 (202..429).  Budget = acquired judgments beyond the 10 initial groups; rounds of 10.


## ideal_accuracy: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.874±0.012  0.871±0.014  0.878±0.011  0.871±0.014  0.874±0.012  0.874±0.013
core_set                         NaN  0.868±0.012  0.873±0.011  0.872±0.013  0.871±0.009  0.874±0.013  0.870±0.013
fisher_dopt                      NaN  0.875±0.011  0.876±0.011  0.881±0.012  0.875±0.010  0.871±0.013  0.874±0.013
initial_only             0.873±0.013          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.875±0.009  0.876±0.011  0.874±0.011  0.877±0.009  0.880±0.009  0.876±0.009
uncertainty                      NaN  0.871±0.013  0.873±0.011  0.873±0.011  0.875±0.012  0.879±0.012  0.879±0.012

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  -0.0 [-0.9,+0.8] p=1.00  -0.4 [-1.4,+0.4] p=1.00  +0.4 [-0.5,+1.3] p=1.00  -0.7 [-1.7,+0.3] p=1.00  -0.6 [-1.6,+0.3] p=1.00  -0.2 [-1.1,+0.8] p=1.00
core_set                 -0.6 [-1.8,+0.5] p=1.00  -0.3 [-1.3,+0.7] p=1.00  -0.2 [-1.3,+0.9] p=1.00  -0.6 [-1.3,+0.1] p=1.00  -0.6 [-1.8,+0.6] p=1.00  -0.6 [-1.8,+0.5] p=1.00
fisher_dopt              +0.0 [-0.6,+0.6] p=1.00  +0.0 [-0.8,+0.8] p=1.00  +0.7 [-0.2,+1.7] p=1.00  -0.2 [-0.9,+0.5] p=1.00  -0.9 [-2.1,+0.1] p=1.00  -0.2 [-1.1,+0.6] p=1.00
uncertainty              -0.4 [-1.2,+0.4] p=1.00  -0.3 [-1.2,+0.6] p=1.00  -0.2 [-0.9,+0.7] p=1.00  -0.2 [-1.1,+0.6] p=1.00  -0.1 [-1.1,+0.8] p=1.00  +0.4 [-0.5,+1.4] p=1.00

## test_decisive_auc: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.889±0.020  0.899±0.018  0.899±0.019  0.904±0.017  0.904±0.017  0.904±0.018
core_set                         NaN  0.896±0.017  0.902±0.018  0.904±0.017  0.905±0.015  0.914±0.012  0.909±0.014
fisher_dopt                      NaN  0.893±0.016  0.901±0.015  0.903±0.016  0.904±0.016  0.903±0.015  0.902±0.016
initial_only             0.883±0.019          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.881±0.017  0.886±0.018  0.889±0.017  0.887±0.017  0.890±0.017  0.890±0.015
uncertainty                      NaN  0.884±0.020  0.893±0.020  0.895±0.020  0.905±0.018  0.907±0.019  0.907±0.019

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  +0.8 [-0.2,+1.7] p=0.78  +1.3 [+0.1,+2.6] p=0.49  +1.0 [-0.6,+2.6] p=0.92  +1.7 [+0.1,+3.2] p=0.49  +1.4 [-0.2,+3.1] p=0.62  +1.3 [-0.1,+2.8] p=0.58
core_set                 +1.5 [+0.3,+2.7] p=0.33  +1.6 [+0.2,+2.8] p=0.33  +1.5 [+0.0,+2.9] p=0.49  +1.8 [+0.6,+3.1] p=0.11  +2.4 [+1.1,+3.8] p=0.03  +1.9 [+0.9,+3.0] p=0.02
fisher_dopt              +1.2 [+0.4,+2.0] p=0.11  +1.5 [+0.5,+2.6] p=0.13  +1.4 [+0.6,+2.2] p=0.03  +1.7 [+0.8,+2.6] p=0.03  +1.3 [+0.3,+2.3] p=0.22  +1.2 [+0.3,+2.0] p=0.25
uncertainty              +0.3 [-0.7,+1.3] p=0.92  +0.7 [-0.5,+1.8] p=0.92  +0.6 [-0.6,+1.5] p=0.92  +1.8 [+0.9,+2.6] p=0.01  +1.7 [+0.4,+3.0] p=0.21  +1.7 [+0.6,+2.8] p=0.08

## Labels saved vs Random (share of judgments; Random's mean at 40 / 60 is the target)

              metric                 strategy  aubc_diff_vs_random  aubc_lo  aubc_hi  aubc_p  saved_vs_random_at_40  saved_vs_random_at_60  saved_40_lo  saved_60_lo  saved_40_hi  saved_60_hi  saved_40_share_unreachable  saved_60_share_unreachable  aubc_p_holm
0     ideal_accuracy              uncertainty               -0.001   -0.006    0.003   0.602                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        1.000
1     ideal_accuracy                 core_set               -0.005   -0.012    0.002   0.211                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        0.846
2     ideal_accuracy  cluster_margin_pairwise               -0.003   -0.009    0.003   0.417                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        1.000
3     ideal_accuracy              fisher_dopt               -0.001   -0.007    0.005   0.719                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        1.000
4  test_decisive_auc              uncertainty                0.011    0.003    0.019   0.012                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        0.023
5  test_decisive_auc                 core_set                0.018    0.007    0.028   0.002                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        0.006
6  test_decisive_auc  cluster_margin_pairwise                0.013    0.001    0.025   0.058                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        0.058
7  test_decisive_auc              fisher_dopt                0.014    0.007    0.021   0.000                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                         1.0        0.001

## Sanity: Random replicate 1 minus Random replicate 0 (should be ~0; p uncorrected)

           metric  budget  diff_vs_random      p
   ideal_accuracy      10         -0.0039 0.5032
   ideal_accuracy      20          0.0045 0.4459
   ideal_accuracy      30          0.0033 0.5310
   ideal_accuracy      40         -0.0011 0.8619
   ideal_accuracy      50          0.0011 0.8873
   ideal_accuracy      60          0.0078 0.2495
test_decisive_auc      10         -0.0022 0.7827
test_decisive_auc      20         -0.0114 0.1246
test_decisive_auc      30         -0.0117 0.0944
test_decisive_auc      40         -0.0076 0.3926
test_decisive_auc      50          0.0046 0.5372
test_decisive_auc      60         -0.0062 0.4447

# Relabeled-data main study: analysis

Complete seeds: 32 (202..429).  Budget = acquired judgments beyond the 10 initial groups; rounds of 10.


## ideal_accuracy: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.860±0.015  0.864±0.015  0.862±0.014  0.863±0.015  0.863±0.016  0.867±0.016
core_set                         NaN  0.865±0.014  0.869±0.013  0.868±0.011  0.866±0.012  0.866±0.012  0.867±0.014
fisher_dopt                      NaN  0.867±0.013  0.858±0.015  0.861±0.013  0.858±0.015  0.859±0.013  0.867±0.015
initial_only             0.857±0.016          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.859±0.013  0.862±0.013  0.866±0.013  0.862±0.012  0.858±0.012  0.860±0.012
uncertainty                      NaN  0.847±0.020  0.865±0.015  0.859±0.017  0.864±0.016  0.866±0.017  0.872±0.016

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  +0.1 [-0.9,+1.1] p=1.00  +0.2 [-1.2,+1.6] p=1.00  -0.4 [-1.6,+0.8] p=1.00  +0.1 [-1.2,+1.3] p=1.00  +0.4 [-0.9,+1.8] p=1.00  +0.7 [-0.4,+1.7] p=1.00
core_set                 +0.6 [-0.4,+1.6] p=1.00  +0.7 [-0.4,+1.8] p=1.00  +0.1 [-1.0,+1.2] p=1.00  +0.4 [-0.9,+1.8] p=1.00  +0.7 [-0.5,+2.0] p=1.00  +0.7 [-0.5,+1.8] p=1.00
fisher_dopt              +0.8 [-0.3,+1.9] p=1.00  -0.3 [-1.8,+1.0] p=1.00  -0.5 [-1.7,+0.6] p=1.00  -0.4 [-1.9,+1.1] p=1.00  +0.1 [-1.3,+1.4] p=1.00  +0.7 [-0.5,+1.9] p=1.00
uncertainty              -1.3 [-2.8,+0.1] p=1.00  +0.3 [-1.0,+1.6] p=1.00  -0.8 [-2.3,+0.6] p=1.00  +0.3 [-1.3,+1.6] p=1.00  +0.7 [-0.8,+2.2] p=1.00  +1.2 [+0.1,+2.3] p=1.00

## test_decisive_auc: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.901±0.016  0.907±0.018  0.915±0.017  0.916±0.017  0.919±0.017  0.923±0.017
core_set                         NaN  0.903±0.017  0.909±0.019  0.918±0.015  0.918±0.015  0.916±0.014  0.916±0.014
fisher_dopt                      NaN  0.911±0.017  0.913±0.017  0.918±0.017  0.917±0.016  0.918±0.017  0.913±0.017
initial_only             0.893±0.016          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.895±0.015  0.903±0.015  0.905±0.014  0.904±0.016  0.905±0.015  0.906±0.015
uncertainty                      NaN  0.891±0.018  0.903±0.017  0.901±0.020  0.912±0.017  0.916±0.016  0.917±0.018

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  +0.6 [-0.4,+1.6] p=1.00  +0.4 [-0.9,+1.6] p=1.00  +1.0 [-0.2,+2.1] p=1.00  +1.1 [-0.1,+2.3] p=0.92  +1.5 [+0.2,+2.7] p=0.54  +1.7 [+0.6,+2.7] p=0.09
core_set                 +0.8 [+0.0,+1.7] p=0.90  +0.5 [-0.6,+1.6] p=1.00  +1.3 [+0.2,+2.4] p=0.53  +1.4 [+0.2,+2.5] p=0.59  +1.1 [-0.0,+2.3] p=0.90  +0.9 [-0.3,+2.1] p=1.00
fisher_dopt              +1.6 [+0.6,+2.5] p=0.09  +0.9 [+0.1,+1.8] p=0.72  +1.3 [+0.4,+2.2] p=0.17  +1.2 [+0.4,+2.1] p=0.18  +1.4 [+0.4,+2.3] p=0.22  +0.6 [-0.3,+1.6] p=1.00
uncertainty              -0.4 [-1.5,+0.7] p=1.00  -0.1 [-1.1,+0.9] p=1.00  -0.4 [-2.2,+1.0] p=1.00  +0.7 [-0.6,+2.0] p=1.00  +1.2 [-0.0,+2.3] p=0.92  +1.0 [-0.2,+2.3] p=1.00

## Labels saved vs Random (share of judgments; Random's mean at 40 / 60 is the target)

              metric                 strategy  aubc_diff_vs_random  aubc_lo  aubc_hi  aubc_p  saved_vs_random_at_40  saved_vs_random_at_60  saved_40_lo  saved_60_lo  saved_40_hi  saved_60_hi  saved_40_share_unreachable  saved_60_share_unreachable  aubc_p_holm
0     ideal_accuracy              uncertainty                0.001   -0.009    0.010   0.876                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                         1.0        1.000
1     ideal_accuracy                 core_set                0.005   -0.003    0.013   0.209                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                         1.0        0.836
2     ideal_accuracy  cluster_margin_pairwise                0.002   -0.007    0.011   0.666                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                         1.0        1.000
3     ideal_accuracy              fisher_dopt                0.001   -0.008    0.009   0.907                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                         1.0        1.000
4  test_decisive_auc              uncertainty                0.003   -0.007    0.013   0.510                  0.167                    NaN       -0.186          NaN         0.75          NaN                       0.011                         1.0        0.510
5  test_decisive_auc                 core_set                0.010    0.001    0.019   0.032                  0.703                    NaN        0.285          NaN         0.75          NaN                       0.004                         1.0        0.096
6  test_decisive_auc  cluster_margin_pairwise                0.010    0.000    0.020   0.053                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                         1.0        0.106
7  test_decisive_auc              fisher_dopt                0.012    0.005    0.018   0.002                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                         1.0        0.006

## Sanity: Random replicate 1 minus Random replicate 0 (should be ~0; p uncorrected)

           metric  budget  diff_vs_random      p
   ideal_accuracy      10          0.0000 1.0000
   ideal_accuracy      20         -0.0056 0.4291
   ideal_accuracy      30          0.0028 0.6806
   ideal_accuracy      40          0.0106 0.2636
   ideal_accuracy      50          0.0100 0.2961
   ideal_accuracy      60          0.0061 0.5111
test_decisive_auc      10          0.0061 0.3197
test_decisive_auc      20         -0.0052 0.4594
test_decisive_auc      30         -0.0027 0.7191
test_decisive_auc      40          0.0015 0.8438
test_decisive_auc      50          0.0063 0.3778
test_decisive_auc      60         -0.0048 0.4301

## Reference conditions (mean ± 95% CI over seeds)

                   ideal_accuracy test_decisive_auc test_decisive_accuracy test_decisive_log_loss
condition                                                                                        
anchors_only          0.891±0.014       0.891±0.019            0.821±0.022            1.018±0.179
full_pool             0.863±0.017       0.918±0.015            0.854±0.019            0.825±0.228
full_pool_shuffled    0.760±0.022       0.596±0.038            0.566±0.031            1.232±0.145
initial_only          0.857±0.016       0.893±0.016            0.811±0.021            0.813±0.153

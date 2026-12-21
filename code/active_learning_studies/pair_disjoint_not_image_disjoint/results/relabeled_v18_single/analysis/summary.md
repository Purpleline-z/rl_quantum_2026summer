# Relabeled-data main study: analysis

Complete seeds: 32 (202..429).  Budget = acquired judgments beyond the 10 initial groups; rounds of 10.


## ideal_accuracy: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.860±0.015  0.867±0.016  0.872±0.014  0.868±0.015  0.867±0.017  0.864±0.015
core_set                         NaN  0.865±0.014  0.860±0.016  0.862±0.012  0.861±0.015  0.858±0.016  0.860±0.013
fisher_dopt                      NaN  0.867±0.013  0.868±0.012  0.870±0.013  0.874±0.013  0.867±0.011  0.869±0.014
initial_only             0.857±0.016          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.859±0.014  0.861±0.013  0.866±0.012  0.869±0.014  0.866±0.014  0.861±0.012
uncertainty                      NaN  0.847±0.020  0.869±0.013  0.862±0.014  0.863±0.015  0.861±0.019  0.872±0.015

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  +0.1 [-1.3,+1.5] p=1.00  +0.5 [-0.6,+1.6] p=1.00  +0.6 [-0.4,+1.8] p=1.00  -0.1 [-2.0,+1.5] p=1.00  +0.2 [-1.6,+2.0] p=1.00  +0.3 [-0.9,+1.5] p=1.00
core_set                 +0.6 [-0.4,+1.7] p=1.00  -0.1 [-1.2,+1.0] p=1.00  -0.4 [-1.2,+0.4] p=1.00  -0.8 [-1.8,+0.1] p=1.00  -0.7 [-2.5,+0.9] p=1.00  -0.1 [-1.1,+0.9] p=1.00
fisher_dopt              +0.8 [-0.3,+2.0] p=1.00  +0.7 [+0.0,+1.4] p=1.00  +0.4 [-0.5,+1.3] p=1.00  +0.5 [-0.6,+1.7] p=1.00  +0.2 [-1.4,+1.9] p=1.00  +0.8 [-0.5,+2.1] p=1.00
uncertainty              -1.3 [-2.8,+0.2] p=1.00  +0.8 [-0.0,+1.5] p=1.00  -0.4 [-1.8,+1.0] p=1.00  -0.6 [-2.3,+1.1] p=1.00  -0.4 [-2.5,+1.4] p=1.00  +1.1 [-0.5,+2.5] p=1.00

## test_decisive_auc: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.901±0.016  0.904±0.015  0.911±0.016  0.909±0.016  0.912±0.016  0.915±0.018
core_set                         NaN  0.903±0.017  0.910±0.015  0.903±0.017  0.902±0.017  0.898±0.017  0.904±0.015
fisher_dopt                      NaN  0.911±0.017  0.910±0.017  0.914±0.018  0.913±0.019  0.920±0.016  0.920±0.015
initial_only             0.893±0.016          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.906±0.014  0.912±0.014  0.909±0.015  0.913±0.015  0.916±0.012  0.915±0.013
uncertainty                      NaN  0.891±0.018  0.898±0.018  0.900±0.020  0.907±0.020  0.913±0.018  0.912±0.020

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  -0.5 [-1.3,+0.3] p=1.00  -0.8 [-1.7,+0.1] p=1.00  +0.2 [-0.7,+1.1] p=1.00  -0.4 [-1.5,+0.7] p=1.00  -0.4 [-1.4,+0.7] p=1.00  +0.0 [-1.1,+1.2] p=1.00
core_set                 -0.3 [-1.2,+0.6] p=1.00  -0.3 [-1.4,+0.8] p=1.00  -0.6 [-2.3,+0.9] p=1.00  -1.1 [-2.6,+0.4] p=1.00  -1.7 [-3.1,-0.5] p=0.33  -1.1 [-2.2,+0.0] p=1.00
fisher_dopt              +0.4 [-0.6,+1.5] p=1.00  -0.2 [-1.0,+0.7] p=1.00  +0.5 [-0.3,+1.3] p=1.00  +0.1 [-0.8,+0.9] p=1.00  +0.4 [-0.6,+1.2] p=1.00  +0.5 [-0.4,+1.4] p=1.00
uncertainty              -1.5 [-2.4,-0.6] p=0.05  -1.5 [-2.5,-0.5] p=0.18  -0.9 [-1.9,+0.0] p=1.00  -0.6 [-1.5,+0.4] p=1.00  -0.3 [-1.4,+0.8] p=1.00  -0.3 [-1.6,+0.9] p=1.00

## Labels saved vs Random (share of judgments; Random's mean at 40 / 60 is the target)

              metric                 strategy  aubc_diff_vs_random  aubc_lo  aubc_hi  aubc_p  saved_vs_random_at_40  saved_vs_random_at_60  saved_40_lo  saved_60_lo  saved_40_hi  saved_60_hi  saved_40_share_unreachable  saved_60_share_unreachable  aubc_p_holm
0     ideal_accuracy              uncertainty               -0.001   -0.011    0.007   0.765                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                       1.000        1.000
1     ideal_accuracy                 core_set               -0.003   -0.009    0.003   0.432                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                       1.000        1.000
2     ideal_accuracy  cluster_margin_pairwise                0.003   -0.005    0.010   0.491                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                       1.000        1.000
3     ideal_accuracy              fisher_dopt                0.006   -0.001    0.012   0.115                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                       1.000        0.462
4  test_decisive_auc              uncertainty               -0.008   -0.016   -0.001   0.044                    NaN                    NaN          NaN        0.026          NaN        0.458                         1.0                       0.536        0.174
5  test_decisive_auc                 core_set               -0.008   -0.019    0.000   0.100                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                       1.000        0.301
6  test_decisive_auc  cluster_margin_pairwise               -0.003   -0.010    0.004   0.394                    NaN                  0.012          NaN        0.012          NaN        0.634                         1.0                       0.445        0.762
7  test_decisive_auc              fisher_dopt                0.003   -0.003    0.008   0.381                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                       1.000        0.762

## Sanity: Random replicate 1 minus Random replicate 0 (should be ~0; p uncorrected)

           metric  budget  diff_vs_random      p
   ideal_accuracy      10         -0.0006 0.9459
   ideal_accuracy      20         -0.0017 0.7809
   ideal_accuracy      30         -0.0117 0.1410
   ideal_accuracy      40         -0.0033 0.7288
   ideal_accuracy      50         -0.0078 0.3174
   ideal_accuracy      60         -0.0045 0.6026
test_decisive_auc      10          0.0055 0.3280
test_decisive_auc      20         -0.0048 0.2800
test_decisive_auc      30          0.0041 0.5100
test_decisive_auc      40         -0.0012 0.8639
test_decisive_auc      50          0.0050 0.2487
test_decisive_auc      60          0.0076 0.2679

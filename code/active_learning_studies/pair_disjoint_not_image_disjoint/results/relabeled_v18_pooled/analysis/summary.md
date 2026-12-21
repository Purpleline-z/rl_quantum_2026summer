# Relabeled-data main study: analysis

Complete seeds: 64 (202..461).  Budget = acquired judgments beyond the 10 initial groups; rounds of 10.


## ideal_accuracy: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.862±0.010  0.868±0.010  0.866±0.010  0.866±0.010  0.867±0.010  0.866±0.011
core_set                         NaN  0.865±0.010  0.869±0.009  0.867±0.009  0.867±0.009  0.865±0.011  0.869±0.009
fisher_dopt                      NaN  0.869±0.010  0.868±0.011  0.869±0.009  0.871±0.010  0.865±0.010  0.874±0.010
initial_only             0.862±0.011          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.863±0.009  0.863±0.010  0.869±0.009  0.867±0.009  0.868±0.009  0.868±0.009
uncertainty                      NaN  0.857±0.012  0.869±0.009  0.867±0.010  0.866±0.010  0.870±0.011  0.875±0.010

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  -0.1 [-0.9,+0.7] p=1.00  +0.5 [-0.5,+1.4] p=1.00  -0.4 [-1.1,+0.4] p=1.00  -0.1 [-1.0,+0.8] p=1.00  -0.1 [-1.0,+0.9] p=1.00  -0.3 [-1.2,+0.6] p=1.00
core_set                 +0.2 [-0.5,+0.8] p=1.00  +0.6 [-0.1,+1.4] p=1.00  -0.2 [-1.1,+0.6] p=1.00  -0.0 [-1.0,+0.9] p=1.00  -0.3 [-1.4,+0.7] p=1.00  +0.1 [-0.8,+0.9] p=1.00
fisher_dopt              +0.5 [-0.2,+1.3] p=1.00  +0.5 [-0.6,+1.6] p=1.00  -0.0 [-0.9,+0.8] p=1.00  +0.4 [-0.5,+1.5] p=1.00  -0.3 [-1.3,+0.6] p=1.00  +0.6 [-0.3,+1.4] p=1.00
uncertainty              -0.6 [-1.6,+0.2] p=1.00  +0.6 [-0.3,+1.6] p=1.00  -0.2 [-1.1,+0.7] p=1.00  -0.1 [-1.1,+0.9] p=1.00  +0.2 [-0.9,+1.2] p=1.00  +0.6 [-0.2,+1.4] p=1.00

## test_decisive_auc: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.906±0.011  0.911±0.011  0.917±0.010  0.919±0.011  0.923±0.010  0.925±0.010
core_set                         NaN  0.902±0.012  0.899±0.013  0.904±0.012  0.906±0.011  0.907±0.011  0.904±0.011
fisher_dopt                      NaN  0.912±0.012  0.916±0.011  0.919±0.011  0.920±0.011  0.921±0.011  0.920±0.011
initial_only             0.896±0.012          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.901±0.010  0.905±0.010  0.907±0.010  0.905±0.011  0.907±0.010  0.909±0.009
uncertainty                      NaN  0.900±0.012  0.908±0.011  0.909±0.012  0.916±0.011  0.919±0.011  0.919±0.012

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  +0.6 [-0.2,+1.3] p=1.00  +0.6 [-0.2,+1.4] p=1.00  +1.0 [+0.1,+2.0] p=0.41  +1.4 [+0.4,+2.3] p=0.10  +1.6 [+0.6,+2.5] p=0.03  +1.6 [+0.8,+2.4] p=0.00
core_set                 +0.2 [-0.5,+0.8] p=1.00  -0.6 [-1.5,+0.3] p=1.00  -0.3 [-1.3,+0.7] p=1.00  +0.1 [-1.0,+1.1] p=1.00  +0.0 [-1.0,+1.0] p=1.00  -0.5 [-1.5,+0.5] p=1.00
fisher_dopt              +1.1 [+0.4,+1.8] p=0.09  +1.1 [+0.4,+1.7] p=0.06  +1.2 [+0.4,+2.0] p=0.10  +1.5 [+0.6,+2.3] p=0.03  +1.5 [+0.7,+2.3] p=0.02  +1.2 [+0.4,+1.8] p=0.05
uncertainty              -0.0 [-0.8,+0.7] p=1.00  +0.3 [-0.4,+1.1] p=1.00  +0.2 [-0.9,+1.2] p=1.00  +1.1 [+0.1,+2.0] p=0.43  +1.2 [+0.4,+2.1] p=0.09  +1.1 [+0.3,+1.9] p=0.23

## Labels saved vs Random (share of judgments; Random's mean at 40 / 60 is the target)

              metric                 strategy  aubc_diff_vs_random  aubc_lo  aubc_hi  aubc_p  saved_vs_random_at_40  saved_vs_random_at_60  saved_40_lo  saved_60_lo  saved_40_hi  saved_60_hi  saved_40_share_unreachable  saved_60_share_unreachable  aubc_p_holm
0     ideal_accuracy              uncertainty                0.001   -0.005    0.007   0.807                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                       1.000        1.000
1     ideal_accuracy                 core_set                0.001   -0.005    0.006   0.847                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                       1.000        1.000
2     ideal_accuracy  cluster_margin_pairwise               -0.001   -0.006    0.005   0.844                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                       1.000        1.000
3     ideal_accuracy              fisher_dopt                0.003   -0.003    0.009   0.363                    NaN                    NaN          NaN          NaN          NaN          NaN                         1.0                       1.000        1.000
4  test_decisive_auc              uncertainty                0.007   -0.000    0.014   0.076                    NaN                  0.590          NaN        0.295          NaN        0.833                         1.0                       0.002        0.153
5  test_decisive_auc                 core_set               -0.002   -0.010    0.006   0.636                    NaN                    NaN          NaN        0.172          NaN        0.833                         1.0                       0.535        0.636
6  test_decisive_auc  cluster_margin_pairwise                0.011    0.004    0.019   0.004                    NaN                  0.749          NaN        0.455          NaN        0.833                         1.0                       0.000        0.013
7  test_decisive_auc              fisher_dopt                0.012    0.006    0.018   0.000                    NaN                  0.833          NaN        0.644          NaN        0.833                         1.0                       0.000        0.001

## Sanity: Random replicate 1 minus Random replicate 0 (should be ~0; p uncorrected)

           metric  budget  diff_vs_random      p
   ideal_accuracy      10          0.0017 0.7086
   ideal_accuracy      20         -0.0084 0.1197
   ideal_accuracy      30          0.0006 0.9021
   ideal_accuracy      40         -0.0025 0.6765
   ideal_accuracy      50          0.0025 0.6394
   ideal_accuracy      60         -0.0033 0.5969
test_decisive_auc      10          0.0006 0.9036
test_decisive_auc      20         -0.0055 0.3117
test_decisive_auc      30         -0.0007 0.9002
test_decisive_auc      40          0.0027 0.6452
test_decisive_auc      50          0.0018 0.7480
test_decisive_auc      60         -0.0024 0.6122

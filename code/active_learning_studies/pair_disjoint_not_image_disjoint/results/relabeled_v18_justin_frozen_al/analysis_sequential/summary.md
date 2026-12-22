# Relabeled-data main study: analysis

Complete seeds: 32 (202..429).  Budget = acquired judgments beyond the 10 initial groups; rounds of 10.


## ideal_accuracy: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.635±0.023  0.636±0.022  0.625±0.025  0.627±0.024  0.635±0.022  0.633±0.024
core_set                         NaN  0.629±0.021  0.636±0.021  0.643±0.020  0.651±0.017  0.653±0.023  0.651±0.023
fisher_dopt                      NaN  0.655±0.021  0.650±0.019  0.650±0.019  0.663±0.021  0.674±0.019  0.666±0.023
initial_only             0.641±0.028          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.648±0.020  0.646±0.016  0.656±0.018  0.653±0.018  0.666±0.017  0.664±0.019
uncertainty                      NaN  0.620±0.027  0.619±0.023  0.610±0.023  0.610±0.025  0.626±0.023  0.625±0.026

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  -1.3 [-2.0,-0.5] p=0.04  -1.0 [-2.4,+0.2] p=1.00  -3.1 [-4.9,-1.3] p=0.04  -2.6 [-4.3,-0.9] p=0.08  -3.1 [-4.6,-1.5] p=0.02  -3.0 [-4.5,-1.7] p=0.00
core_set                 -1.8 [-3.0,-0.6] p=0.08  -1.0 [-2.3,+0.3] p=1.00  -1.3 [-2.8,+0.3] p=1.00  -0.3 [-1.4,+0.8] p=1.00  -1.2 [-2.5,-0.0] p=0.85  -1.3 [-2.7,+0.2] p=0.88
fisher_dopt              +0.7 [-0.4,+2.1] p=1.00  +0.4 [-0.8,+1.7] p=1.00  -0.6 [-1.9,+0.7] p=1.00  +1.0 [-0.9,+2.8] p=1.00  +0.8 [-0.5,+2.2] p=1.00  +0.2 [-1.0,+1.5] p=1.00
uncertainty              -2.8 [-4.3,-1.4] p=0.02  -2.6 [-4.0,-1.3] p=0.02  -4.5 [-6.1,-2.9] p=0.00  -4.3 [-6.0,-2.8] p=0.00  -4.0 [-5.5,-2.6] p=0.00  -3.9 [-5.6,-2.4] p=0.00

## test_decisive_auc: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.898±0.019  0.910±0.016  0.908±0.015  0.915±0.015  0.918±0.015  0.918±0.014
core_set                         NaN  0.896±0.019  0.906±0.015  0.911±0.015  0.914±0.015  0.915±0.014  0.919±0.014
fisher_dopt                      NaN  0.901±0.017  0.900±0.014  0.906±0.014  0.911±0.014  0.913±0.014  0.915±0.013
initial_only             0.893±0.019          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.898±0.015  0.905±0.014  0.906±0.013  0.909±0.014  0.908±0.014  0.910±0.014
uncertainty                      NaN  0.897±0.017  0.896±0.017  0.900±0.016  0.901±0.017  0.904±0.018  0.905±0.017

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  +0.0 [-0.6,+0.6] p=1.00  +0.5 [-0.1,+1.1] p=1.00  +0.2 [-0.4,+0.7] p=1.00  +0.6 [+0.0,+1.0] p=0.80  +1.0 [+0.5,+1.5] p=0.02  +0.8 [+0.2,+1.4] p=0.31
core_set                 -0.2 [-1.1,+0.6] p=1.00  +0.1 [-0.5,+0.7] p=1.00  +0.5 [-0.1,+1.1] p=1.00  +0.5 [-0.3,+1.2] p=1.00  +0.7 [-0.0,+1.4] p=1.00  +0.9 [+0.2,+1.5] p=0.29
fisher_dopt              +0.3 [-0.4,+1.0] p=1.00  -0.5 [-1.1,+0.1] p=1.00  -0.1 [-0.8,+0.6] p=1.00  +0.1 [-0.5,+0.7] p=1.00  +0.5 [+0.1,+1.0] p=0.65  +0.4 [-0.1,+0.9] p=1.00
uncertainty              -0.1 [-0.9,+0.6] p=1.00  -0.8 [-1.8,+0.1] p=1.00  -0.7 [-1.4,+0.1] p=1.00  -0.8 [-1.7,-0.0] p=1.00  -0.4 [-1.4,+0.4] p=1.00  -0.6 [-1.3,+0.1] p=1.00

## Labels saved vs Random (share of judgments; Random's mean at 40 / 60 is the target)

              metric                 strategy  aubc_diff_vs_random  aubc_lo  aubc_hi  aubc_p  saved_vs_random_at_40  saved_vs_random_at_60  saved_40_lo  saved_60_lo  saved_40_hi  saved_60_hi  saved_40_share_unreachable  saved_60_share_unreachable  aubc_p_holm
0     ideal_accuracy              uncertainty               -0.037   -0.049   -0.026   0.000                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000        0.000
1     ideal_accuracy                 core_set               -0.011   -0.019   -0.004   0.009                    NaN                    NaN          NaN        0.007          NaN        0.365                       1.000                       0.924        0.017
2     ideal_accuracy  cluster_margin_pairwise               -0.023   -0.035   -0.012   0.001                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000        0.002
3     ideal_accuracy              fisher_dopt                0.004   -0.006    0.015   0.429                    NaN                  0.320          NaN        0.177          NaN        0.833                       1.000                       0.080        0.429
4  test_decisive_auc              uncertainty               -0.006   -0.013    0.001   0.131                    NaN                    NaN       -0.492        0.008        0.277        0.407                       0.866                       0.934        0.393
5  test_decisive_auc                 core_set                0.004   -0.001    0.010   0.150                  0.332                  0.526       -0.306        0.097        0.606        0.734                       0.002                       0.002        0.393
6  test_decisive_auc  cluster_margin_pairwise                0.005    0.001    0.009   0.022                  0.501                  0.444        0.015        0.315        0.673        0.778                       0.002                       0.002        0.087
7  test_decisive_auc              fisher_dopt                0.001   -0.002    0.005   0.488                  0.055                  0.335       -0.312        0.098        0.672        0.580                       0.022                       0.038        0.488

## Sanity: Random replicate 1 minus Random replicate 0 (should be ~0; p uncorrected)

           metric  budget  diff_vs_random      p
   ideal_accuracy      10         -0.0039 0.6933
   ideal_accuracy      20          0.0045 0.6928
   ideal_accuracy      30         -0.0011 0.9270
   ideal_accuracy      40          0.0190 0.1126
   ideal_accuracy      50          0.0117 0.2662
   ideal_accuracy      60         -0.0084 0.5000
test_decisive_auc      10          0.0051 0.2895
test_decisive_auc      20         -0.0006 0.8827
test_decisive_auc      30         -0.0032 0.4413
test_decisive_auc      40         -0.0057 0.1473
test_decisive_auc      50          0.0002 0.9640
test_decisive_auc      60         -0.0023 0.5328

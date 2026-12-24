# Relabeled-data main study: analysis

Complete seeds: 32 (202..429).  Budget = acquired judgments beyond the 10 initial groups; rounds of 10.


## ideal_accuracy: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.710±0.021  0.689±0.025  0.693±0.025  0.690±0.026  0.700±0.023  0.698±0.025
core_set                         NaN  0.722±0.017  0.719±0.017  0.725±0.018  0.731±0.017  0.728±0.019  0.727±0.019
fisher_dopt                      NaN  0.722±0.019  0.727±0.018  0.732±0.017  0.736±0.018  0.734±0.018  0.737±0.017
initial_only             0.725±0.020          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.722±0.018  0.722±0.016  0.722±0.016  0.727±0.015  0.731±0.015  0.732±0.014
uncertainty                      NaN  0.703±0.024  0.695±0.023  0.695±0.025  0.697±0.025  0.694±0.023  0.689±0.023

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  -1.2 [-2.3,-0.2] p=0.50  -3.4 [-4.9,-1.8] p=0.00  -2.9 [-4.6,-1.3] p=0.03  -3.7 [-5.4,-2.1] p=0.00  -3.1 [-4.9,-1.4] p=0.03  -3.4 [-5.0,-1.9] p=0.00
core_set                 -0.0 [-1.2,+1.3] p=1.00  -0.3 [-1.5,+1.0] p=1.00  +0.3 [-1.0,+1.6] p=1.00  +0.4 [-0.7,+1.5] p=1.00  -0.3 [-1.8,+1.0] p=1.00  -0.5 [-1.9,+0.7] p=1.00
fisher_dopt              -0.0 [-0.9,+0.9] p=1.00  +0.5 [-0.5,+1.6] p=1.00  +0.9 [-0.1,+2.0] p=1.00  +0.9 [-0.3,+2.1] p=1.00  +0.3 [-1.3,+1.9] p=1.00  +0.5 [-0.8,+1.8] p=1.00
uncertainty              -1.9 [-3.3,-0.7] p=0.11  -2.7 [-4.1,-1.4] p=0.01  -2.8 [-4.3,-1.4] p=0.02  -3.0 [-4.9,-1.2] p=0.05  -3.8 [-5.6,-2.0] p=0.01  -4.3 [-5.9,-2.6] p=0.00

## test_decisive_auc: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.900±0.019  0.905±0.018  0.912±0.017  0.917±0.015  0.922±0.012  0.922±0.012
core_set                         NaN  0.903±0.016  0.911±0.017  0.922±0.013  0.930±0.013  0.933±0.013  0.933±0.012
fisher_dopt                      NaN  0.908±0.018  0.920±0.015  0.926±0.014  0.929±0.013  0.932±0.012  0.937±0.012
initial_only             0.897±0.019          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.909±0.015  0.912±0.015  0.920±0.013  0.927±0.013  0.927±0.011  0.931±0.012
uncertainty                      NaN  0.897±0.019  0.897±0.019  0.899±0.018  0.900±0.017  0.905±0.017  0.907±0.018

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  -0.9 [-1.7,-0.1] p=0.77  -0.7 [-1.7,+0.1] p=1.00  -0.9 [-2.1,+0.2] p=1.00  -0.9 [-2.0,+0.0] p=1.00  -0.4 [-1.3,+0.3] p=1.00  -0.9 [-1.7,-0.2] p=0.43
core_set                 -0.5 [-1.5,+0.3] p=1.00  -0.2 [-1.6,+1.2] p=1.00  +0.1 [-1.1,+1.3] p=1.00  +0.3 [-0.7,+1.2] p=1.00  +0.6 [-0.2,+1.5] p=1.00  +0.2 [-0.6,+0.9] p=1.00
fisher_dopt              -0.1 [-0.9,+0.6] p=1.00  +0.7 [+0.0,+1.7] p=1.00  +0.5 [-0.4,+1.4] p=1.00  +0.2 [-0.4,+0.9] p=1.00  +0.5 [-0.1,+1.0] p=1.00  +0.6 [+0.2,+1.0] p=0.27
uncertainty              -1.2 [-2.0,-0.5] p=0.03  -1.6 [-2.4,-0.8] p=0.02  -2.2 [-3.3,-1.1] p=0.01  -2.6 [-3.7,-1.6] p=0.00  -2.2 [-3.4,-1.0] p=0.02  -2.4 [-3.8,-1.1] p=0.03

## Labels saved vs Random (share of judgments; Random's mean at 40 / 60 is the target)

              metric                 strategy  aubc_diff_vs_random  aubc_lo  aubc_hi  aubc_p  saved_vs_random_at_40  saved_vs_random_at_60  saved_40_lo  saved_60_lo  saved_40_hi  saved_60_hi  saved_40_share_unreachable  saved_60_share_unreachable  aubc_p_holm
0     ideal_accuracy              uncertainty               -0.031   -0.044   -0.018   0.000                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000        0.000
1     ideal_accuracy                 core_set               -0.001   -0.010    0.008   0.883                    NaN                    NaN          NaN        0.029          NaN        0.833                       1.000                       0.426        0.883
2     ideal_accuracy  cluster_margin_pairwise               -0.029   -0.040   -0.019   0.000                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000        0.000
3     ideal_accuracy              fisher_dopt                0.005   -0.002    0.013   0.203                    NaN                  0.492          NaN        0.042          NaN        0.790                       1.000                       0.096        0.407
4  test_decisive_auc              uncertainty               -0.020   -0.030   -0.012   0.000                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000        0.001
5  test_decisive_auc                 core_set                0.001   -0.007    0.009   0.844                  0.097                  0.249       -0.246        0.069        0.364        0.517                       0.044                       0.248        0.844
6  test_decisive_auc  cluster_margin_pairwise               -0.008   -0.015   -0.001   0.033                    NaN                    NaN       -0.473        0.020        0.179        0.382                       0.781                       0.986        0.099
7  test_decisive_auc              fisher_dopt                0.004   -0.001    0.009   0.130                  0.169                  0.185       -0.284        0.049        0.534        0.559                       0.000                       0.002        0.261

## Sanity: Random replicate 1 minus Random replicate 0 (should be ~0; p uncorrected)

           metric  budget  diff_vs_random      p
   ideal_accuracy      10         -0.0073 0.3815
   ideal_accuracy      20         -0.0050 0.5870
   ideal_accuracy      30         -0.0039 0.6566
   ideal_accuracy      40         -0.0006 0.9398
   ideal_accuracy      50          0.0039 0.6165
   ideal_accuracy      60         -0.0095 0.2434
test_decisive_auc      10         -0.0012 0.8337
test_decisive_auc      20         -0.0000 0.9933
test_decisive_auc      30         -0.0013 0.7890
test_decisive_auc      40          0.0067 0.1255
test_decisive_auc      50         -0.0026 0.5388
test_decisive_auc      60          0.0029 0.5661

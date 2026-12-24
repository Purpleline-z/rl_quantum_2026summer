# Relabeled-data main study: analysis

Complete seeds: 32 (202..429).  Budget = acquired judgments beyond the 10 initial groups; rounds of 10.


## ideal_accuracy: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.710±0.021  0.716±0.023  0.712±0.024  0.717±0.023  0.709±0.024  0.709±0.021
core_set                         NaN  0.722±0.017  0.729±0.018  0.731±0.017  0.729±0.017  0.730±0.017  0.724±0.018
fisher_dopt                      NaN  0.722±0.019  0.728±0.018  0.725±0.021  0.731±0.019  0.728±0.019  0.732±0.019
initial_only             0.725±0.020          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.721±0.017  0.724±0.018  0.724±0.018  0.731±0.015  0.732±0.016  0.732±0.016
uncertainty                      NaN  0.703±0.024  0.707±0.023  0.701±0.021  0.705±0.020  0.713±0.019  0.695±0.022

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  -1.1 [-2.1,-0.0] p=0.86  -0.8 [-2.1,+0.5] p=1.00  -1.2 [-2.6,+0.1] p=1.00  -1.4 [-2.7,-0.1] p=0.86  -2.3 [-3.8,-0.8] p=0.17  -2.3 [-4.0,-0.6] p=0.28
core_set                 +0.1 [-1.0,+1.3] p=1.00  +0.5 [-0.6,+1.6] p=1.00  +0.7 [-0.4,+1.7] p=1.00  -0.1 [-1.3,+0.9] p=1.00  -0.2 [-1.2,+0.8] p=1.00  -0.8 [-1.9,+0.3] p=1.00
fisher_dopt              +0.1 [-1.0,+1.1] p=1.00  +0.5 [-0.8,+1.8] p=1.00  +0.1 [-1.3,+1.4] p=1.00  +0.0 [-1.0,+1.0] p=1.00  -0.4 [-1.3,+0.5] p=1.00  +0.0 [-1.1,+1.2] p=1.00
uncertainty              -1.8 [-3.0,-0.6] p=0.12  -1.7 [-3.3,-0.2] p=0.78  -2.3 [-3.4,-1.2] p=0.01  -2.5 [-3.9,-1.4] p=0.01  -1.9 [-3.4,-0.6] p=0.26  -3.7 [-5.2,-2.3] p=0.00

## test_decisive_auc: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.900±0.019  0.909±0.014  0.917±0.011  0.923±0.012  0.926±0.012  0.927±0.012
core_set                         NaN  0.903±0.016  0.920±0.016  0.925±0.014  0.932±0.014  0.934±0.013  0.933±0.013
fisher_dopt                      NaN  0.908±0.018  0.916±0.016  0.923±0.014  0.928±0.013  0.931±0.012  0.934±0.012
initial_only             0.897±0.019          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.910±0.015  0.916±0.013  0.921±0.012  0.925±0.012  0.927±0.012  0.928±0.011
uncertainty                      NaN  0.897±0.019  0.902±0.019  0.905±0.019  0.908±0.017  0.911±0.017  0.922±0.015

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  -0.9 [-1.6,-0.2] p=0.28  -0.7 [-1.5,+0.1] p=1.00  -0.4 [-1.2,+0.3] p=1.00  -0.2 [-1.0,+0.7] p=1.00  -0.1 [-0.9,+0.8] p=1.00  -0.1 [-1.0,+0.7] p=1.00
core_set                 -0.6 [-1.5,+0.3] p=1.00  +0.4 [-0.6,+1.4] p=1.00  +0.4 [-0.5,+1.3] p=1.00  +0.7 [+0.0,+1.4] p=0.88  +0.7 [+0.1,+1.4] p=0.78  +0.5 [-0.2,+1.1] p=1.00
fisher_dopt              -0.2 [-1.1,+0.6] p=1.00  +0.0 [-1.0,+1.0] p=1.00  +0.2 [-0.4,+1.0] p=1.00  +0.3 [-0.4,+0.9] p=1.00  +0.4 [-0.1,+0.9] p=1.00  +0.5 [-0.1,+1.1] p=1.00
uncertainty              -1.3 [-2.0,-0.6] p=0.04  -1.4 [-2.4,-0.4] p=0.20  -1.6 [-2.9,-0.5] p=0.28  -1.7 [-2.7,-0.7] p=0.09  -1.5 [-2.7,-0.4] p=0.28  -0.6 [-1.3,+0.2] p=1.00

## Labels saved vs Random (share of judgments; Random's mean at 40 / 60 is the target)

              metric                 strategy  aubc_diff_vs_random  aubc_lo  aubc_hi  aubc_p  saved_vs_random_at_40  saved_vs_random_at_60  saved_40_lo  saved_60_lo  saved_40_hi  saved_60_hi  saved_40_share_unreachable  saved_60_share_unreachable  aubc_p_holm
0     ideal_accuracy              uncertainty               -0.023   -0.034   -0.013   0.000                    NaN                    NaN        0.543        0.168        0.573        0.705                       0.999                       0.996        0.001
1     ideal_accuracy                 core_set                0.000   -0.009    0.009   0.954                  0.275                    NaN       -0.157        0.203        0.750        0.833                       0.336                       0.428        1.000
2     ideal_accuracy  cluster_margin_pairwise               -0.015   -0.026   -0.004   0.015                    NaN                    NaN       -0.176        0.340        0.572        0.774                       0.974                       0.968        0.045
3     ideal_accuracy              fisher_dopt                0.000   -0.008    0.008   0.911                  0.009                  0.010       -0.460        0.019        0.750        0.833                       0.227                       0.316        1.000
4  test_decisive_auc              uncertainty               -0.013   -0.022   -0.005   0.004                    NaN                    NaN       -0.498        0.001       -0.281        0.117                       0.738                       0.918        0.015
5  test_decisive_auc                 core_set                0.004   -0.003    0.010   0.309                  0.286                  0.432        0.023        0.213        0.591        0.695                       0.002                       0.022        0.813
6  test_decisive_auc  cluster_margin_pairwise               -0.004   -0.011    0.003   0.271                 -0.147                    NaN       -0.454        0.012        0.264        0.438                       0.250                       0.523        0.813
7  test_decisive_auc              fisher_dopt                0.002   -0.002    0.007   0.358                  0.182                  0.323       -0.166        0.081        0.527        0.553                       0.001                       0.030        0.813

## Sanity: Random replicate 1 minus Random replicate 0 (should be ~0; p uncorrected)

           metric  budget  diff_vs_random      p
   ideal_accuracy      10          0.0022 0.7234
   ideal_accuracy      20          0.0067 0.4511
   ideal_accuracy      30          0.0050 0.5459
   ideal_accuracy      40          0.0095 0.0943
   ideal_accuracy      50          0.0073 0.2352
   ideal_accuracy      60         -0.0045 0.5222
test_decisive_auc      10          0.0035 0.4241
test_decisive_auc      20          0.0040 0.4774
test_decisive_auc      30          0.0015 0.8241
test_decisive_auc      40          0.0018 0.7862
test_decisive_auc      50          0.0077 0.1428
test_decisive_auc      60          0.0019 0.7301

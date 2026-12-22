# Relabeled-data main study: analysis

Complete seeds: 32 (202..429).  Budget = acquired judgments beyond the 10 initial groups; rounds of 10.


## ideal_accuracy: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.635±0.023  0.605±0.020  0.619±0.022  0.615±0.025  0.605±0.023  0.602±0.025
core_set                         NaN  0.629±0.021  0.636±0.020  0.643±0.021  0.650±0.018  0.652±0.020  0.648±0.020
fisher_dopt                      NaN  0.655±0.021  0.651±0.022  0.656±0.020  0.658±0.022  0.669±0.017  0.676±0.024
initial_only             0.641±0.028          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.641±0.021  0.649±0.015  0.653±0.016  0.657±0.016  0.663±0.017  0.670±0.017
uncertainty                      NaN  0.620±0.027  0.604±0.025  0.617±0.023  0.607±0.023  0.618±0.024  0.608±0.030

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  -0.6 [-1.3,+0.0] p=0.84  -4.4 [-5.8,-3.1] p=0.00  -3.4 [-4.9,-2.1] p=0.00  -4.2 [-6.2,-2.4] p=0.00  -5.7 [-7.4,-4.1] p=0.00  -6.8 [-8.4,-5.0] p=0.00
core_set                 -1.2 [-2.6,+0.2] p=1.00  -1.3 [-2.9,+0.4] p=1.00  -1.0 [-3.0,+0.8] p=1.00  -0.7 [-2.2,+0.7] p=1.00  -1.1 [-2.8,+0.5] p=1.00  -2.1 [-3.6,-0.7] p=0.11
fisher_dopt              +1.4 [+0.1,+2.9] p=0.76  +0.3 [-1.2,+1.8] p=1.00  +0.3 [-1.2,+1.8] p=1.00  +0.1 [-1.4,+1.6] p=1.00  +0.6 [-1.0,+2.0] p=1.00  +0.7 [-0.5,+1.9] p=1.00
uncertainty              -2.1 [-3.7,-0.7] p=0.13  -4.5 [-6.2,-2.7] p=0.00  -3.7 [-5.5,-1.8] p=0.01  -5.1 [-6.7,-3.5] p=0.00  -4.5 [-6.1,-2.7] p=0.00  -6.1 [-8.0,-4.4] p=0.00

## test_decisive_auc: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.898±0.019  0.902±0.017  0.907±0.017  0.913±0.017  0.914±0.016  0.913±0.016
core_set                         NaN  0.896±0.019  0.902±0.016  0.911±0.015  0.913±0.015  0.917±0.014  0.920±0.013
fisher_dopt                      NaN  0.901±0.017  0.905±0.014  0.907±0.013  0.912±0.013  0.913±0.013  0.915±0.013
initial_only             0.893±0.019          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.899±0.017  0.901±0.016  0.903±0.015  0.909±0.015  0.909±0.014  0.912±0.014
uncertainty                      NaN  0.897±0.017  0.898±0.016  0.900±0.018  0.904±0.017  0.903±0.017  0.904±0.017

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  -0.1 [-0.6,+0.4] p=1.00  +0.2 [-0.6,+1.0] p=1.00  +0.4 [-0.2,+1.1] p=1.00  +0.4 [-0.3,+1.1] p=1.00  +0.5 [-0.1,+1.1] p=1.00  +0.2 [-0.4,+0.8] p=1.00
core_set                 -0.3 [-1.0,+0.4] p=1.00  +0.2 [-0.7,+1.1] p=1.00  +0.8 [+0.1,+1.6] p=1.00  +0.4 [-0.3,+1.1] p=1.00  +0.8 [-0.0,+1.5] p=1.00  +0.8 [+0.3,+1.4] p=0.21
fisher_dopt              +0.2 [-0.5,+0.9] p=1.00  +0.5 [-0.2,+1.2] p=1.00  +0.4 [-0.2,+0.9] p=1.00  +0.3 [-0.2,+0.8] p=1.00  +0.4 [+0.0,+0.8] p=1.00  +0.3 [-0.1,+0.8] p=1.00
uncertainty              -0.2 [-0.9,+0.4] p=1.00  -0.3 [-1.1,+0.5] p=1.00  -0.3 [-1.0,+0.5] p=1.00  -0.4 [-1.2,+0.4] p=1.00  -0.6 [-1.5,+0.2] p=1.00  -0.8 [-1.8,+0.1] p=1.00

## Labels saved vs Random (share of judgments; Random's mean at 40 / 60 is the target)

              metric                 strategy  aubc_diff_vs_random  aubc_lo  aubc_hi  aubc_p  saved_vs_random_at_40  saved_vs_random_at_60  saved_40_lo  saved_60_lo  saved_40_hi  saved_60_hi  saved_40_share_unreachable  saved_60_share_unreachable  aubc_p_holm
0     ideal_accuracy              uncertainty               -0.043   -0.055   -0.032   0.000                    NaN                    NaN        0.750          NaN        0.750          NaN                       1.000                       1.000        0.000
1     ideal_accuracy                 core_set               -0.012   -0.024   -0.002   0.039                    NaN                    NaN       -0.435        0.030        0.523        0.548                       0.632                       0.984        0.078
2     ideal_accuracy  cluster_margin_pairwise               -0.042   -0.052   -0.032   0.000                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000        0.000
3     ideal_accuracy              fisher_dopt                0.005   -0.004    0.016   0.316                  0.125                  0.143       -0.314        0.017        0.750        0.560                       0.002                       0.106        0.316
4  test_decisive_auc              uncertainty               -0.004   -0.011    0.002   0.228                    NaN                    NaN       -0.469        0.006        0.271        0.529                       0.807                       0.938        0.457
5  test_decisive_auc                 core_set                0.005   -0.001    0.010   0.122                  0.321                  0.462       -0.125        0.108        0.554        0.660                       0.000                       0.002        0.367
6  test_decisive_auc  cluster_margin_pairwise                0.003   -0.002    0.007   0.251                  0.178                  0.364       -0.180        0.090        0.531        0.595                       0.034                       0.117        0.457
7  test_decisive_auc              fisher_dopt                0.004    0.000    0.007   0.051                  0.155                  0.343       -0.271        0.044        0.750        0.674                       0.012                       0.047        0.206

## Sanity: Random replicate 1 minus Random replicate 0 (should be ~0; p uncorrected)

           metric  budget  diff_vs_random      p
   ideal_accuracy      10         -0.0089 0.3810
   ideal_accuracy      20         -0.0028 0.8003
   ideal_accuracy      30          0.0067 0.6437
   ideal_accuracy      40         -0.0151 0.1771
   ideal_accuracy      50          0.0022 0.8292
   ideal_accuracy      60         -0.0056 0.4838
test_decisive_auc      10         -0.0020 0.6193
test_decisive_auc      20          0.0023 0.6222
test_decisive_auc      30         -0.0046 0.1696
test_decisive_auc      40          0.0013 0.8080
test_decisive_auc      50         -0.0008 0.8398
test_decisive_auc      60         -0.0003 0.9226

# Relabeled-data main study: analysis

Complete seeds: 16 (202..413).  Budget = acquired judgments beyond the 10 initial groups; rounds of 10.


## ideal_accuracy: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.934±0.017  0.933±0.011  0.935±0.013  0.935±0.012  0.931±0.016  0.938±0.013
core_set                         NaN  0.941±0.016  0.942±0.014  0.950±0.014  0.942±0.015  0.939±0.018  0.942±0.012
fisher_dopt                      NaN  0.938±0.014  0.933±0.015  0.938±0.017  0.940±0.014  0.945±0.016  0.942±0.014
initial_only             0.935±0.013          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.932±0.011  0.935±0.010  0.930±0.012  0.934±0.013  0.932±0.013  0.935±0.013
uncertainty                      NaN  0.938±0.015  0.938±0.013  0.935±0.013  0.934±0.014  0.940±0.015  0.939±0.014

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  +0.2 [-1.1,+1.2] p=1.00  -0.2 [-1.2,+1.0] p=1.00  +0.6 [-0.7,+1.6] p=1.00  +0.2 [-0.7,+1.1] p=1.00  -0.2 [-1.5,+1.2] p=1.00  +0.2 [-1.2,+1.7] p=1.00
core_set                 +0.8 [-0.4,+2.0] p=1.00  +0.7 [-0.2,+1.8] p=1.00  +2.0 [+0.8,+3.3] p=0.25  +0.8 [-0.8,+2.4] p=1.00  +0.6 [-1.0,+2.3] p=1.00  +0.7 [-0.7,+1.9] p=1.00
fisher_dopt              +0.5 [-0.7,+1.6] p=1.00  -0.2 [-1.2,+0.9] p=1.00  +0.8 [-0.3,+2.0] p=1.00  +0.6 [-0.9,+2.0] p=1.00  +1.3 [+0.3,+2.2] p=0.54  +0.7 [-0.1,+1.4] p=1.00
uncertainty              +0.5 [-0.3,+1.3] p=1.00  +0.3 [-1.0,+1.5] p=1.00  +0.6 [-0.6,+1.7] p=1.00  +0.1 [-1.5,+1.3] p=1.00  +0.7 [-0.7,+2.1] p=1.00  +0.3 [-1.0,+1.7] p=1.00

## test_decisive_auc: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.903±0.034  0.901±0.029  0.906±0.030  0.916±0.026  0.926±0.028  0.927±0.027
core_set                         NaN  0.900±0.031  0.916±0.027  0.912±0.030  0.908±0.027  0.917±0.022  0.921±0.021
fisher_dopt                      NaN  0.923±0.023  0.924±0.019  0.936±0.019  0.930±0.021  0.935±0.019  0.939±0.018
initial_only             0.896±0.033          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.904±0.026  0.913±0.022  0.912±0.022  0.919±0.020  0.920±0.017  0.922±0.019
uncertainty                      NaN  0.920±0.028  0.919±0.020  0.925±0.020  0.927±0.022  0.928±0.021  0.924±0.022

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  -0.1 [-2.1,+1.8] p=1.00  -1.2 [-3.1,+0.7] p=1.00  -0.7 [-3.0,+1.3] p=1.00  -0.4 [-1.8,+1.2] p=1.00  +0.6 [-1.3,+2.4] p=1.00  +0.5 [-1.1,+2.0] p=1.00
core_set                 -0.5 [-1.8,+0.9] p=1.00  +0.3 [-1.3,+1.9] p=1.00  -0.0 [-1.7,+1.6] p=1.00  -1.1 [-2.9,+0.7] p=1.00  -0.3 [-1.5,+1.1] p=1.00  -0.1 [-1.5,+1.4] p=1.00
fisher_dopt              +1.9 [+0.8,+3.1] p=0.15  +1.1 [+0.0,+2.3] p=1.00  +2.4 [+1.0,+4.0] p=0.18  +1.1 [-0.3,+2.4] p=1.00  +1.6 [+0.3,+2.7] p=0.56  +1.7 [+0.8,+2.7] p=0.08
uncertainty              +1.6 [+0.5,+2.8] p=0.42  +0.6 [-0.8,+1.9] p=1.00  +1.3 [-0.5,+2.8] p=1.00  +0.8 [-0.4,+1.9] p=1.00  +0.8 [-0.4,+1.9] p=1.00  +0.2 [-1.1,+1.5] p=1.00

## Labels saved vs Random (share of judgments; Random's mean at 40 / 60 is the target)

              metric                 strategy  aubc_diff_vs_random  aubc_lo  aubc_hi  aubc_p  saved_vs_random_at_40  saved_vs_random_at_60  saved_40_lo  saved_60_lo  saved_40_hi  saved_60_hi  saved_40_share_unreachable  saved_60_share_unreachable  aubc_p_holm
0     ideal_accuracy              uncertainty                0.004   -0.006    0.013   0.420                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000        0.840
1     ideal_accuracy                 core_set                0.009    0.000    0.019   0.067                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000        0.266
2     ideal_accuracy  cluster_margin_pairwise                0.001   -0.007    0.010   0.772                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000        0.840
3     ideal_accuracy              fisher_dopt                0.006   -0.001    0.013   0.121                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000        0.362
4  test_decisive_auc              uncertainty                0.009    0.000    0.017   0.076                  0.750                  0.571        0.050        0.287        0.750        0.833                       0.022                       0.032        0.227
5  test_decisive_auc                 core_set               -0.003   -0.015    0.009   0.670                 -0.371                    NaN       -0.472        0.008        0.685        0.774                       0.316                       0.471        1.000
6  test_decisive_auc  cluster_margin_pairwise               -0.002   -0.018    0.013   0.800                 -0.087                  0.228       -0.361        0.052        0.750        0.639                       0.161                       0.220        1.000
7  test_decisive_auc              fisher_dopt                0.016    0.007    0.026   0.005                  0.750                  0.833        0.332        0.525        0.750        0.833                       0.000                       0.000        0.021

## Sanity: Random replicate 1 minus Random replicate 0 (should be ~0; p uncorrected)

           metric  budget  diff_vs_random      p
   ideal_accuracy      10          0.0033 0.7093
   ideal_accuracy      20          0.0078 0.3431
   ideal_accuracy      30          0.0156 0.0635
   ideal_accuracy      40          0.0145 0.1204
   ideal_accuracy      50          0.0056 0.5903
   ideal_accuracy      60          0.0067 0.4039
test_decisive_auc      10          0.0026 0.7473
test_decisive_auc      20          0.0053 0.4369
test_decisive_auc      30          0.0072 0.4379
test_decisive_auc      40         -0.0107 0.1605
test_decisive_auc      50         -0.0088 0.3543
test_decisive_auc      60         -0.0229 0.0697

## Reference conditions (mean ± 95% CI over seeds)

                   ideal_accuracy test_decisive_auc test_decisive_accuracy test_decisive_log_loss
condition                                                                                        
anchors_only          0.942±0.015       0.871±0.024            0.785±0.030            1.582±0.359
full_pool             0.924±0.018       0.931±0.020            0.861±0.018            0.609±0.162
full_pool_shuffled    0.812±0.033       0.607±0.071            0.583±0.044            1.931±0.429
initial_only          0.935±0.013       0.896±0.033            0.814±0.037            0.691±0.203

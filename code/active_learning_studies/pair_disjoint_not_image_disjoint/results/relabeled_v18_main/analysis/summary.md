# Relabeled-data main study: analysis

Complete seeds: 9 (202..406).  Budget = acquired judgments beyond the 10 initial groups; rounds of 10.


## ideal_accuracy: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.851±0.024  0.833±0.036  0.835±0.032  0.833±0.031  0.831±0.031  0.835±0.033
core_set                         NaN  0.849±0.024  0.857±0.017  0.857±0.024  0.861±0.015  0.853±0.025  0.851±0.015
fisher_dopt                      NaN  0.857±0.023  0.845±0.029  0.845±0.022  0.849±0.030  0.845±0.025  0.853±0.033
initial_only             0.841±0.025          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.839±0.021  0.837±0.025  0.836±0.024  0.835±0.026  0.831±0.020  0.838±0.020
uncertainty                      NaN  0.835±0.038  0.841±0.029  0.837±0.028  0.847±0.022  0.837±0.035  0.859±0.014

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  +1.2 [-0.5,+2.5] p=1.00  -0.4 [-3.8,+2.7] p=1.00  -0.1 [-3.2,+2.7] p=1.00  -0.2 [-3.1,+2.6] p=1.00  +0.0 [-3.0,+3.1] p=1.00  -0.3 [-2.7,+1.8] p=1.00
core_set                 +1.0 [-0.5,+2.5] p=1.00  +2.0 [+0.5,+3.7] p=1.00  +2.1 [+0.2,+3.8] p=1.00  +2.6 [+0.5,+5.5] p=1.00  +2.2 [-0.5,+4.5] p=1.00  +1.3 [-0.7,+3.2] p=1.00
fisher_dopt              +1.8 [+0.0,+3.6] p=1.00  +0.8 [-2.1,+3.4] p=1.00  +0.9 [-1.5,+3.3] p=1.00  +1.4 [-1.5,+4.8] p=1.00  +1.4 [-0.8,+3.5] p=1.00  +1.5 [-0.9,+3.9] p=1.00
uncertainty              -0.4 [-4.0,+2.5] p=1.00  +0.4 [-2.4,+2.8] p=1.00  +0.1 [-3.2,+3.2] p=1.00  +1.2 [-1.8,+4.0] p=1.00  +0.6 [-2.8,+2.8] p=1.00  +2.1 [+0.9,+3.3] p=0.30

## test_decisive_auc: mean (95% CI half-width) by budget

budget                            0            10           20           30           40           50           60
family                                                                                                            
cluster_margin_pairwise          NaN  0.914±0.040  0.928±0.036  0.933±0.037  0.934±0.034  0.940±0.026  0.939±0.033
core_set                         NaN  0.913±0.048  0.922±0.052  0.927±0.044  0.940±0.039  0.939±0.035  0.941±0.032
fisher_dopt                      NaN  0.939±0.031  0.937±0.034  0.944±0.035  0.939±0.037  0.943±0.033  0.941±0.030
initial_only             0.910±0.044          NaN          NaN          NaN          NaN          NaN          NaN
random                           NaN  0.908±0.031  0.919±0.032  0.923±0.031  0.932±0.024  0.931±0.032  0.932±0.034
uncertainty                      NaN  0.914±0.047  0.922±0.044  0.929±0.034  0.936±0.033  0.942±0.031  0.944±0.032

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                        10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                     
cluster_margin_pairwise  +0.5 [-0.8,+1.8] p=1.00  +0.9 [-0.5,+2.4] p=1.00  +1.0 [-0.5,+2.5] p=1.00  +0.3 [-1.1,+1.6] p=1.00  +0.9 [-0.4,+2.1] p=1.00  +0.7 [-0.3,+1.9] p=1.00
core_set                 +0.4 [-1.5,+2.3] p=1.00  +0.3 [-2.1,+2.5] p=1.00  +0.5 [-1.9,+2.2] p=1.00  +0.9 [-1.1,+2.4] p=1.00  +0.8 [-0.2,+1.6] p=1.00  +0.8 [-0.0,+1.7] p=1.00
fisher_dopt              +3.1 [+1.6,+4.8] p=0.15  +1.8 [+0.6,+2.9] p=0.50  +2.1 [+0.8,+3.4] p=0.47  +0.7 [-0.6,+2.1] p=1.00  +1.2 [-0.1,+2.7] p=1.00  +0.9 [-1.0,+2.7] p=1.00
uncertainty              +0.6 [-1.1,+2.1] p=1.00  +0.3 [-1.4,+1.9] p=1.00  +0.7 [-0.9,+2.1] p=1.00  +0.5 [-0.9,+2.0] p=1.00  +1.1 [-0.2,+2.2] p=1.00  +1.2 [-0.3,+2.6] p=1.00

## Labels saved vs Random (share of judgments; Random's mean at 40 / 60 is the target)

              metric                 strategy  aubc_diff_vs_random  aubc_lo  aubc_hi  saved_vs_random_at_40  saved_vs_random_at_60  saved_40_lo  saved_60_lo  saved_40_hi  saved_60_hi  saved_40_share_unreachable  saved_60_share_unreachable
0     ideal_accuracy              uncertainty                0.007   -0.012    0.024                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000
1     ideal_accuracy                 core_set                0.019    0.004    0.031                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000
2     ideal_accuracy  cluster_margin_pairwise                0.000   -0.022    0.020                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000
3     ideal_accuracy              fisher_dopt                0.013   -0.005    0.032                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000
4  test_decisive_auc              uncertainty                0.007   -0.003    0.016                  0.168                  0.422       -0.297        0.047         0.75        0.833                       0.026                       0.053
5  test_decisive_auc                 core_set                0.006   -0.007    0.018                  0.170                  0.434       -0.439        0.123         0.75        0.833                       0.056                       0.018
6  test_decisive_auc  cluster_margin_pairwise                0.007   -0.002    0.017                  0.329                  0.519       -0.209        0.061         0.75        0.833                       0.030                       0.083
7  test_decisive_auc              fisher_dopt                0.016    0.008    0.025                  0.750                  0.833        0.368        0.592         0.75        0.833                       0.000                       0.074

## Sanity: Random replicate 1 minus Random replicate 0 (should be ~0; p uncorrected)

           metric  budget  diff_vs_random      p
   ideal_accuracy      10          0.0119 0.4186
   ideal_accuracy      20         -0.0119 0.4379
   ideal_accuracy      30          0.0020 0.9036
   ideal_accuracy      40          0.0278 0.2321
   ideal_accuracy      50          0.0079 0.7438
   ideal_accuracy      60          0.0020 0.9268
test_decisive_auc      10          0.0185 0.0609
test_decisive_auc      20         -0.0080 0.6016
test_decisive_auc      30          0.0025 0.8694
test_decisive_auc      40          0.0071 0.5996
test_decisive_auc      50         -0.0042 0.7340
test_decisive_auc      60         -0.0028 0.7951

## Reference conditions (mean ± 95% CI over seeds)

                   ideal_accuracy test_decisive_auc test_decisive_accuracy test_decisive_log_loss
condition                                                                                        
anchors_only          0.865±0.038       0.910±0.045            0.863±0.050            0.931±0.476
full_pool             0.837±0.038       0.931±0.037            0.874±0.038            0.859±0.605
full_pool_shuffled    0.742±0.042       0.574±0.064            0.539±0.053            1.225±0.202
initial_only          0.841±0.025       0.910±0.044            0.828±0.064            0.650±0.293

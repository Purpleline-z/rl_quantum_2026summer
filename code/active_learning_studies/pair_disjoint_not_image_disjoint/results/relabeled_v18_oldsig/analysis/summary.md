# Relabeled-data main study: analysis

Complete seeds: 16 (202..413).  Budget = acquired judgments beyond the 10 initial groups; rounds of 10.


## ideal_accuracy: mean (95% CI half-width) by budget

budget                                 0            10           20           30           40           50           60
family                                                                                                                 
badge_pairs                           NaN  0.859±0.017  0.860±0.018  0.869±0.020  0.869±0.012  0.866±0.023  0.869±0.017
cluster_quota_uncertainty_lf          NaN  0.862±0.019  0.872±0.012  0.860±0.017  0.867±0.016  0.864±0.020  0.871±0.020
dpp_pairs                             NaN  0.859±0.022  0.866±0.016  0.875±0.016  0.868±0.019  0.876±0.008  0.868±0.022
ensemble_bald                         NaN  0.863±0.019  0.864±0.020  0.871±0.020  0.877±0.018  0.873±0.019  0.865±0.019
ensemble_bald_decisive                NaN  0.860±0.019  0.866±0.014  0.864±0.021  0.853±0.026  0.859±0.026  0.860±0.022
fass_pairs                            NaN  0.860±0.020  0.858±0.017  0.852±0.020  0.856±0.019  0.852±0.023  0.854±0.022
image_coverage_uncertainty            NaN  0.852±0.018  0.848±0.017  0.871±0.013  0.867±0.016  0.873±0.015  0.864±0.015
initial_only                  0.848±0.018          NaN          NaN          NaN          NaN          NaN          NaN
laplace_bald                          NaN  0.866±0.013  0.871±0.015  0.856±0.025  0.858±0.017  0.873±0.019  0.858±0.015
random                                NaN  0.856±0.016  0.856±0.018  0.857±0.019  0.852±0.018  0.852±0.017  0.855±0.015

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                             10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                          
badge_pairs                   +0.3 [-1.2,+1.8] p=1.00  +0.4 [-0.8,+1.7] p=1.00  +1.3 [-0.5,+2.8] p=1.00  +1.7 [+0.1,+3.7] p=1.00  +1.5 [-0.8,+3.5] p=1.00  +1.5 [-0.2,+3.3] p=1.00
cluster_quota_uncertainty_lf  +0.6 [-0.6,+1.8] p=1.00  +1.6 [+0.7,+2.5] p=0.27  +0.4 [-0.8,+1.5] p=1.00  +1.5 [+0.2,+3.1] p=1.00  +1.2 [+0.2,+2.3] p=1.00  +1.6 [-0.1,+3.0] p=1.00
dpp_pairs                     +0.3 [-1.3,+2.0] p=1.00  +1.0 [-0.7,+2.7] p=1.00  +1.8 [+0.5,+3.1] p=0.88  +1.6 [-0.7,+3.9] p=1.00  +2.5 [+1.3,+3.7] p=0.09  +1.3 [-0.2,+2.9] p=1.00
ensemble_bald                 +0.7 [-0.3,+1.7] p=1.00  +0.8 [-0.8,+2.1] p=1.00  +1.4 [-0.7,+3.2] p=1.00  +2.5 [+1.0,+4.1] p=0.40  +2.1 [+0.3,+3.9] p=1.00  +1.0 [-0.3,+2.4] p=1.00
ensemble_bald_decisive        +0.4 [-0.7,+1.5] p=1.00  +1.0 [-0.7,+2.7] p=1.00  +0.7 [-1.1,+2.4] p=1.00  +0.1 [-2.3,+2.3] p=1.00  +0.8 [-1.3,+2.4] p=1.00  +0.6 [-1.2,+2.1] p=1.00
fass_pairs                    +0.4 [-0.9,+1.8] p=1.00  +0.2 [-1.8,+2.2] p=1.00  -0.5 [-2.1,+1.1] p=1.00  +0.4 [-1.9,+2.7] p=1.00  +0.0 [-2.0,+1.7] p=1.00  -0.1 [-2.3,+1.8] p=1.00
image_coverage_uncertainty    -0.4 [-2.2,+1.1] p=1.00  -0.8 [-2.5,+0.9] p=1.00  +1.4 [+0.3,+2.6] p=1.00  +1.5 [-0.1,+3.0] p=1.00  +2.1 [+0.8,+3.5] p=0.52  +0.9 [-0.2,+2.0] p=1.00
laplace_bald                  +1.0 [+0.0,+2.1] p=1.00  +1.5 [+0.2,+2.7] p=1.00  -0.1 [-3.0,+2.1] p=1.00  +0.6 [-1.2,+2.5] p=1.00  +2.1 [-0.2,+4.3] p=1.00  +0.3 [-0.7,+1.3] p=1.00

## test_decisive_auc: mean (95% CI half-width) by budget

budget                                 0            10           20           30           40           50           60
family                                                                                                                 
badge_pairs                           NaN  0.918±0.023  0.924±0.025  0.933±0.024  0.931±0.027  0.923±0.028  0.927±0.029
cluster_quota_uncertainty_lf          NaN  0.911±0.023  0.915±0.024  0.926±0.020  0.927±0.025  0.924±0.023  0.932±0.021
dpp_pairs                             NaN  0.917±0.025  0.913±0.025  0.915±0.025  0.911±0.026  0.918±0.027  0.922±0.026
ensemble_bald                         NaN  0.911±0.022  0.915±0.020  0.913±0.020  0.920±0.021  0.921±0.022  0.920±0.022
ensemble_bald_decisive                NaN  0.912±0.023  0.920±0.019  0.922±0.019  0.917±0.022  0.920±0.022  0.921±0.021
fass_pairs                            NaN  0.916±0.025  0.915±0.029  0.909±0.032  0.919±0.025  0.925±0.024  0.923±0.024
image_coverage_uncertainty            NaN  0.905±0.026  0.920±0.021  0.923±0.020  0.924±0.022  0.926±0.022  0.925±0.026
initial_only                  0.905±0.023          NaN          NaN          NaN          NaN          NaN          NaN
laplace_bald                          NaN  0.909±0.022  0.914±0.023  0.919±0.022  0.919±0.025  0.918±0.028  0.926±0.027
random                                NaN  0.903±0.017  0.913±0.021  0.915±0.019  0.920±0.019  0.921±0.021  0.920±0.024

Paired difference to Random (percentage points; + = better), 95% bootstrap CI, Holm-adjusted p

budget                                             10                       20                       30                       40                       50                       60
strategy                                                                                                                                                                          
badge_pairs                   +1.4 [+0.2,+2.4] p=1.00  +1.1 [+0.1,+2.0] p=1.00  +1.8 [+0.8,+3.0] p=0.30  +1.1 [+0.0,+2.2] p=1.00  +0.2 [-1.5,+1.6] p=1.00  +0.7 [-0.7,+1.9] p=1.00
cluster_quota_uncertainty_lf  +0.7 [-0.3,+1.8] p=1.00  +0.1 [-1.2,+1.4] p=1.00  +1.1 [+0.2,+1.9] p=1.00  +0.7 [-0.2,+1.7] p=1.00  +0.3 [-0.6,+1.2] p=1.00  +1.2 [+0.1,+2.4] p=1.00
dpp_pairs                     +1.3 [+0.1,+2.4] p=1.00  -0.0 [-1.3,+1.1] p=1.00  +0.0 [-1.4,+1.4] p=1.00  -0.9 [-2.1,+0.3] p=1.00  -0.3 [-1.3,+0.6] p=1.00  +0.2 [-0.8,+1.1] p=1.00
ensemble_bald                 +0.8 [+0.0,+1.5] p=1.00  +0.2 [-0.7,+1.0] p=1.00  -0.2 [-1.2,+0.9] p=1.00  +0.0 [-1.2,+1.1] p=1.00  -0.0 [-1.6,+1.4] p=1.00  +0.0 [-1.6,+1.6] p=1.00
ensemble_bald_decisive        +0.8 [-0.1,+1.8] p=1.00  +0.7 [-0.3,+1.5] p=1.00  +0.7 [-0.2,+1.6] p=1.00  -0.3 [-1.4,+0.9] p=1.00  -0.2 [-1.1,+0.7] p=1.00  +0.1 [-1.2,+1.4] p=1.00
fass_pairs                    +1.3 [+0.1,+2.3] p=1.00  +0.1 [-1.4,+1.3] p=1.00  -0.6 [-2.4,+0.9] p=1.00  -0.0 [-1.4,+1.1] p=1.00  +0.3 [-0.7,+1.3] p=1.00  +0.3 [-0.9,+1.3] p=1.00
image_coverage_uncertainty    +0.2 [-0.9,+1.2] p=1.00  +0.6 [-0.5,+1.7] p=1.00  +0.8 [+0.0,+1.7] p=1.00  +0.4 [-0.6,+1.5] p=1.00  +0.4 [-0.7,+1.6] p=1.00  +0.6 [-0.6,+1.9] p=1.00
laplace_bald                  +0.6 [-0.4,+1.5] p=1.00  +0.0 [-1.1,+1.1] p=1.00  +0.4 [-0.9,+1.6] p=1.00  -0.1 [-1.6,+1.4] p=1.00  -0.3 [-2.0,+1.2] p=1.00  +0.6 [-1.5,+2.4] p=1.00

## Labels saved vs Random (share of judgments; Random's mean at 40 / 60 is the target)

               metric                      strategy  aubc_diff_vs_random  aubc_lo  aubc_hi  aubc_p  saved_vs_random_at_40  saved_vs_random_at_60  saved_40_lo  saved_60_lo  saved_40_hi  saved_60_hi  saved_40_share_unreachable  saved_60_share_unreachable  aubc_p_holm
0      ideal_accuracy        ensemble_bald_decisive                0.006   -0.007    0.018   0.385                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000        0.769
1      ideal_accuracy                 ensemble_bald                0.014    0.005    0.024   0.015                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000        0.088
2      ideal_accuracy                  laplace_bald                0.009   -0.002    0.021   0.164                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000        0.493
3      ideal_accuracy  cluster_quota_uncertainty_lf                0.011    0.005    0.018   0.003                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000        0.028
4      ideal_accuracy                    fass_pairs                0.001   -0.012    0.012   0.910                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000        0.910
5      ideal_accuracy                   badge_pairs                0.011    0.001    0.023   0.075                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000        0.305
6      ideal_accuracy    image_coverage_uncertainty                0.008    0.001    0.015   0.061                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000        0.305
7      ideal_accuracy                     dpp_pairs                0.014    0.005    0.023   0.009                    NaN                    NaN          NaN          NaN          NaN          NaN                       1.000                       1.000        0.060
8   test_decisive_auc        ensemble_bald_decisive                0.003   -0.003    0.009   0.376                  0.510                    NaN       -0.424          NaN         0.75          NaN                       0.209                       1.000        1.000
9   test_decisive_auc                 ensemble_bald                0.001   -0.007    0.009   0.768                  0.007                    NaN       -0.413          NaN         0.75          NaN                       0.310                       1.000        1.000
10  test_decisive_auc                  laplace_bald                0.002   -0.009    0.012   0.723                 -0.305                    NaN       -0.474          NaN         0.75          NaN                       0.225                       1.000        1.000
11  test_decisive_auc  cluster_quota_uncertainty_lf                0.007    0.000    0.014   0.066                  0.385                  0.588        0.120        0.067         0.75        0.833                       0.000                       0.020        0.462
12  test_decisive_auc                    fass_pairs                0.002   -0.008    0.011   0.648                 -0.018                    NaN       -0.245          NaN         0.75          NaN                       0.167                       1.000        1.000
13  test_decisive_auc                   badge_pairs                0.010    0.002    0.018   0.022                  0.666                  0.775        0.336        0.571         0.75        0.833                       0.001                       0.002        0.180
14  test_decisive_auc    image_coverage_uncertainty                0.005   -0.002    0.012   0.207                  0.500                    NaN       -0.276          NaN         0.75          NaN                       0.040                       1.000        1.000
15  test_decisive_auc                     dpp_pairs                0.001   -0.009    0.010   0.912                 -0.361                  0.087       -0.465        0.015         0.75        0.833                       0.286                       0.273        1.000

## Sanity: Random replicate 1 minus Random replicate 0 (should be ~0; p uncorrected)

           metric  budget  diff_vs_random      p
   ideal_accuracy      10          0.0045 0.6429
   ideal_accuracy      20         -0.0179 0.0561
   ideal_accuracy      30          0.0033 0.7183
   ideal_accuracy      40          0.0145 0.3179
   ideal_accuracy      50          0.0179 0.2532
   ideal_accuracy      60          0.0067 0.6002
test_decisive_auc      10          0.0067 0.3784
test_decisive_auc      20         -0.0045 0.6141
test_decisive_auc      30         -0.0021 0.8076
test_decisive_auc      40          0.0066 0.4074
test_decisive_auc      50          0.0024 0.7616
test_decisive_auc      60         -0.0022 0.7586

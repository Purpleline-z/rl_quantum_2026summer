# Extra controls vs original recipe (paired by seed, 32 discovery seeds; points = x100; permutation p, NOT Holm-adjusted)

100 epochs (CosineAnnealingLR period also becomes 100 epochs; updates 960 -> 3200) minus original 30 epochs
  A ideal_accuracy: +7.2 [+5.5,+8.9] p=0.0000 (+29/-2)
  A pref_auc: +1.8 [+1.3,+2.3] p=0.0000 (+28/-3)
  B ideal_accuracy: -0.6 [-2.2,+1.2] p=0.5813 (+10/-18)
  B pref_auc: +0.6 [-0.0,+1.1] p=0.0632 (+24/-7)
  C ideal_accuracy: +4.4 [+2.3,+6.6] p=0.0005 (+18/-3)
  C pref_auc: +3.0 [+1.5,+4.5] p=0.0006 (+23/-9)

B with 147 samples/epoch (ideal-anchor samples ~ A's; optimizer updates 300, bad-image samples ~22/epoch vs A's ~75) vs A and vs original B
  A - Bmatched ideal_accuracy: -2.4 [-3.9,-0.9] p=0.0051 (+9/-19)
  A - Bmatched pref_auc: +4.2 [+3.3,+5.2] p=0.0000 (+29/-2)
  B(original) - Bmatched ideal_accuracy: +7.4 [+5.2,+9.7] p=0.0000 (+27/-2)
  B(original) - Bmatched pref_auc: +0.5 [-0.3,+1.5] p=0.2722 (+18/-13)

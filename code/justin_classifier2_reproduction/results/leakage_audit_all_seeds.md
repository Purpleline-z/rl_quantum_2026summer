# Leakage audit, 35 seeds ([42, 79, 123, 202, 303, 400, 401, 402, 403, 404, 405, 406, 407, 408, 409, 410, 411, 412, 413, 414, 415, 416, 417, 418, 419, 420, 421, 422, 423, 424, 425, 426, 427, 428, 429]); numbers = images shared with the held-out set (path / SHA-256): seeds affected, max over seeds

| training source x test source | seeds with path overlap | seeds with SHA-256 overlap | max path | max SHA-256 |
|---|---|---|---|---|
| human_pairwise_raw x ideal_test | 0 | 0 | 0 | 0 |
| human_pairwise_raw x pair_test | 0 | 13 | 0 | 1 |
| human_pairwise_used x ideal_test | 0 | 0 | 0 | 0 |
| human_pairwise_used x pair_test | 0 | 0 | 0 | 0 |
| ideal_references x ideal_test | 0 | 0 | 0 | 0 |
| ideal_references x pair_test | 0 | 0 | 0 | 0 |
| trajectory_raw x ideal_test | 0 | 35 | 0 | 18 |
| trajectory_raw x pair_test | 35 | 35 | 68 | 68 |
| trajectory_used x ideal_test | 0 | 0 | 0 | 0 |
| trajectory_used x pair_test | 0 | 0 | 0 | 0 |
| bad_raw x ideal_test | 0 | 0 | 0 | 0 |
| bad_raw x pair_test | 13 | 13 | 2 | 2 |
| bad_used x ideal_test | 0 | 0 | 0 | 0 |
| bad_used x pair_test | 0 | 0 | 0 | 0 |

ideal test x pair test (both held out): seeds with SHA-256 overlap 0

Sources actually used for training with ANY overlap: none

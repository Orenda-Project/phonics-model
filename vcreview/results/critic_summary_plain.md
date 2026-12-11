| fold | config | training data | train clips | top-1 mean (sd over seeds) | top-3 | mean p(intended) | clips gained / lost vs real only | top-1 difference vs real only, 95% interval |
|---|---|---|---|---|---|---|---|---|
| A (test n=41) | wavlm10_gates_mlp | real_only | 47 | 0.176 (0.039, 5 seeds) | 0.439 | 0.150 | - | - |
| A (test n=41) | wavlm10_gates_mlp | conv5_only_plain | 235 | 0.215 (0.052, 5 seeds) | 0.493 | 0.197 | 6 / 2 | +0.039 [-0.068, +0.146] |
| A (test n=41) | wavlm10_gates_mlp | real+conv1_plain | 94 | 0.254 (0.053, 5 seeds) | 0.527 | 0.224 | 3 / 1 | +0.078 [-0.000, +0.166] |
| A (test n=41) | wavlm10_gates_mlp | real+conv5_plain | 282 | 0.244 (0.034, 5 seeds) | 0.537 | 0.216 | 7 / 1 | +0.068 [-0.029, +0.176] |
| A (test n=41) | wavlm10_gates_mlp | real_only_aug30 | 47 | 0.200 (0.018, 5 seeds) | 0.366 | 0.171 | 2 / 0 | +0.024 [-0.049, +0.102] |
| A (test n=41) | wavlm8_gates_lr | real_only | 47 | 0.268 (0.000, 1 seeds) | 0.390 | 0.139 | - | - |
| A (test n=41) | wavlm8_gates_lr | conv5_only_plain | 235 | 0.195 (0.000, 1 seeds) | 0.659 | 0.196 | 3 / 6 | -0.073 [-0.220, +0.073] |
| A (test n=41) | wavlm8_gates_lr | real+conv1_plain | 94 | 0.268 (0.000, 1 seeds) | 0.610 | 0.202 | 3 / 3 | +0.000 [-0.122, +0.122] |
| A (test n=41) | wavlm8_gates_lr | real+conv5_plain | 282 | 0.220 (0.000, 1 seeds) | 0.585 | 0.230 | 3 / 5 | -0.049 [-0.171, +0.098] |
| A (test n=41) | wavlm8_gates_lr | real_only_aug30 | 47 | 0.293 (0.000, 1 seeds) | 0.463 | 0.188 | 4 / 3 | +0.024 [-0.098, +0.146] |
| B (test n=23) | wavlm10_gates_mlp | real_only | 41 | 0.383 (0.051, 5 seeds) | 0.617 | 0.352 | - | - |
| B (test n=23) | wavlm10_gates_mlp | conv5_only_plain | 205 | 0.357 (0.017, 5 seeds) | 0.626 | 0.330 | 0 / 3 | -0.026 [-0.165, +0.096] |
| B (test n=23) | wavlm10_gates_mlp | real+conv1_plain | 82 | 0.426 (0.043, 5 seeds) | 0.635 | 0.397 | 1 / 1 | +0.043 [-0.061, +0.139] |
| B (test n=23) | wavlm10_gates_mlp | real+conv5_plain | 246 | 0.452 (0.044, 5 seeds) | 0.661 | 0.420 | 0 / 0 | +0.070 [+0.000, +0.139] |
| B (test n=23) | wavlm10_gates_mlp | real_only_aug30 | 41 | 0.374 (0.059, 5 seeds) | 0.609 | 0.342 | 0 / 0 | -0.009 [-0.061, +0.035] |
| B (test n=23) | wavlm8_gates_lr | real_only | 41 | 0.435 (0.000, 1 seeds) | 0.565 | 0.301 | - | - |
| B (test n=23) | wavlm8_gates_lr | conv5_only_plain | 205 | 0.348 (0.000, 1 seeds) | 0.609 | 0.321 | 3 / 5 | -0.087 [-0.304, +0.130] |
| B (test n=23) | wavlm8_gates_lr | real+conv1_plain | 82 | 0.391 (0.000, 1 seeds) | 0.652 | 0.367 | 3 / 4 | -0.043 [-0.261, +0.174] |
| B (test n=23) | wavlm8_gates_lr | real+conv5_plain | 246 | 0.435 (0.000, 1 seeds) | 0.609 | 0.387 | 3 / 3 | +0.000 [-0.217, +0.217] |
| B (test n=23) | wavlm8_gates_lr | real_only_aug30 | 41 | 0.435 (0.000, 1 seeds) | 0.522 | 0.344 | 1 / 1 | +0.000 [-0.130, +0.130] |

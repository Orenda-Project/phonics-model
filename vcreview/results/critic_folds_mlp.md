| fold | config | training data | train clips | top-1 mean (sd over seeds) | top-3 | mean p(intended) | clips gained / lost vs real only | top-1 difference vs real only, 95% interval |
|---|---|---|---|---|---|---|---|---|
| A (test n=41) | wavlm10_gates_mlp | real_only | 47 | 0.176 (0.039, 5 seeds) | 0.439 | 0.150 | - | - |
| A (test n=41) | wavlm10_gates_mlp | conv5_only_f0 | 235 | 0.132 (0.040, 5 seeds) | 0.400 | 0.129 | 1 / 1 | -0.044 [-0.127, +0.029] |
| A (test n=41) | wavlm10_gates_mlp | conv5_only_plain | 235 | 0.215 (0.052, 5 seeds) | 0.493 | 0.197 | 6 / 2 | +0.039 [-0.068, +0.146] |
| A (test n=41) | wavlm10_gates_mlp | real+conv1_f0 | 94 | 0.171 (0.046, 5 seeds) | 0.444 | 0.154 | 0 / 0 | -0.005 [-0.054, +0.044] |
| A (test n=41) | wavlm10_gates_mlp | real+conv1_plain | 94 | 0.254 (0.053, 5 seeds) | 0.527 | 0.224 | 3 / 1 | +0.078 [-0.000, +0.166] |
| A (test n=41) | wavlm10_gates_mlp | real+conv5_f0 | 282 | 0.161 (0.029, 5 seeds) | 0.483 | 0.153 | 1 / 0 | -0.015 [-0.073, +0.044] |
| A (test n=41) | wavlm10_gates_mlp | real+conv5_plain | 282 | 0.244 (0.034, 5 seeds) | 0.537 | 0.216 | 7 / 1 | +0.068 [-0.029, +0.176] |
| A (test n=41) | wavlm10_gates_mlp | real_only_aug30 | 47 | 0.200 (0.018, 5 seeds) | 0.366 | 0.171 | 2 / 0 | +0.024 [-0.049, +0.102] |
| B (test n=23) | wavlm10_gates_mlp | real_only | 41 | 0.383 (0.051, 5 seeds) | 0.617 | 0.352 | - | - |
| B (test n=23) | wavlm10_gates_mlp | conv5_only_f0 | 205 | 0.391 (0.055, 5 seeds) | 0.670 | 0.364 | 3 / 2 | +0.009 [-0.139, +0.165] |
| B (test n=23) | wavlm10_gates_mlp | conv5_only_plain | 205 | 0.357 (0.017, 5 seeds) | 0.626 | 0.330 | 0 / 3 | -0.026 [-0.165, +0.096] |
| B (test n=23) | wavlm10_gates_mlp | real+conv1_f0 | 82 | 0.391 (0.027, 5 seeds) | 0.652 | 0.386 | 0 / 1 | +0.009 [-0.070, +0.078] |
| B (test n=23) | wavlm10_gates_mlp | real+conv1_plain | 82 | 0.426 (0.043, 5 seeds) | 0.635 | 0.397 | 1 / 1 | +0.043 [-0.061, +0.139] |
| B (test n=23) | wavlm10_gates_mlp | real+conv5_f0 | 246 | 0.417 (0.065, 5 seeds) | 0.678 | 0.403 | 1 / 1 | +0.035 [-0.096, +0.139] |
| B (test n=23) | wavlm10_gates_mlp | real+conv5_plain | 246 | 0.452 (0.044, 5 seeds) | 0.661 | 0.420 | 0 / 0 | +0.070 [+0.000, +0.139] |
| B (test n=23) | wavlm10_gates_mlp | real_only_aug30 | 41 | 0.374 (0.059, 5 seeds) | 0.609 | 0.342 | 0 / 0 | -0.009 [-0.061, +0.035] |

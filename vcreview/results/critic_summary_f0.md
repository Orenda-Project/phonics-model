| fold | config | training data | train clips | top-1 mean (sd over seeds) | top-3 | mean p(intended) | clips gained / lost vs real only | top-1 difference vs real only, 95% interval |
|---|---|---|---|---|---|---|---|---|
| A (test n=41) | wavlm10_gates_mlp | real_only | 47 | 0.176 (0.039, 5 seeds) | 0.439 | 0.150 | - | - |
| A (test n=41) | wavlm10_gates_mlp | conv5_only_f0 | 235 | 0.132 (0.040, 5 seeds) | 0.400 | 0.129 | 1 / 1 | -0.044 [-0.127, +0.029] |
| A (test n=41) | wavlm10_gates_mlp | real+conv1_f0 | 94 | 0.171 (0.046, 5 seeds) | 0.444 | 0.154 | 0 / 0 | -0.005 [-0.054, +0.044] |
| A (test n=41) | wavlm10_gates_mlp | real+conv5_f0 | 282 | 0.161 (0.029, 5 seeds) | 0.483 | 0.153 | 1 / 0 | -0.015 [-0.073, +0.044] |
| A (test n=41) | wavlm10_gates_mlp | real_only_aug30 | 47 | 0.200 (0.018, 5 seeds) | 0.366 | 0.171 | 2 / 0 | +0.024 [-0.049, +0.102] |
| A (test n=41) | wavlm8_gates_lr | real_only | 47 | 0.268 (0.000, 1 seeds) | 0.390 | 0.139 | - | - |
| A (test n=41) | wavlm8_gates_lr | conv5_only_f0 | 235 | 0.195 (0.000, 1 seeds) | 0.439 | 0.166 | 4 / 7 | -0.073 [-0.220, +0.073] |
| A (test n=41) | wavlm8_gates_lr | real+conv1_f0 | 94 | 0.293 (0.000, 1 seeds) | 0.463 | 0.191 | 2 / 1 | +0.024 [-0.049, +0.098] |
| A (test n=41) | wavlm8_gates_lr | real+conv5_f0 | 282 | 0.244 (0.000, 1 seeds) | 0.537 | 0.201 | 4 / 5 | -0.024 [-0.171, +0.122] |
| A (test n=41) | wavlm8_gates_lr | real_only_aug30 | 47 | 0.293 (0.000, 1 seeds) | 0.463 | 0.188 | 4 / 3 | +0.024 [-0.098, +0.146] |
| B (test n=23) | wavlm10_gates_mlp | real_only | 41 | 0.383 (0.051, 5 seeds) | 0.617 | 0.352 | - | - |
| B (test n=23) | wavlm10_gates_mlp | conv5_only_f0 | 205 | 0.391 (0.055, 5 seeds) | 0.670 | 0.364 | 3 / 2 | +0.009 [-0.139, +0.165] |
| B (test n=23) | wavlm10_gates_mlp | real+conv1_f0 | 82 | 0.391 (0.027, 5 seeds) | 0.652 | 0.386 | 0 / 1 | +0.009 [-0.070, +0.078] |
| B (test n=23) | wavlm10_gates_mlp | real+conv5_f0 | 246 | 0.417 (0.065, 5 seeds) | 0.678 | 0.403 | 1 / 1 | +0.035 [-0.096, +0.139] |
| B (test n=23) | wavlm10_gates_mlp | real_only_aug30 | 41 | 0.374 (0.059, 5 seeds) | 0.609 | 0.342 | 0 / 0 | -0.009 [-0.061, +0.035] |
| B (test n=23) | wavlm8_gates_lr | real_only | 41 | 0.435 (0.000, 1 seeds) | 0.565 | 0.301 | - | - |
| B (test n=23) | wavlm8_gates_lr | conv5_only_f0 | 205 | 0.478 (0.000, 1 seeds) | 0.739 | 0.398 | 5 / 4 | +0.043 [-0.217, +0.304] |
| B (test n=23) | wavlm8_gates_lr | real+conv1_f0 | 82 | 0.478 (0.000, 1 seeds) | 0.696 | 0.372 | 3 / 2 | +0.043 [-0.130, +0.217] |
| B (test n=23) | wavlm8_gates_lr | real+conv5_f0 | 246 | 0.435 (0.000, 1 seeds) | 0.783 | 0.397 | 4 / 4 | +0.000 [-0.261, +0.261] |
| B (test n=23) | wavlm8_gates_lr | real_only_aug30 | 41 | 0.435 (0.000, 1 seeds) | 0.522 | 0.344 | 1 / 1 | +0.000 [-0.130, +0.130] |

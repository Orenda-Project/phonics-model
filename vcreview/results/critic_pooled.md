| config | training data | pooled top-1 (64 clips) | real only | difference [95% interval] | clips gained / lost | pooled top-3 diff | pooled p(intended) diff |
|---|---|---|---|---|---|---|---|
| wavlm10_gates_mlp | conv5_only_f0 | 0.225 | 0.250 | -0.025 [-0.100, +0.050] | 4 / 3 | -0.006 | -0.005 |
| wavlm10_gates_mlp | conv5_only_plain | 0.266 | 0.250 | +0.016 [-0.069, +0.097] | 6 / 5 | +0.037 | +0.012 |
| wavlm10_gates_mlp | real+conv1_f0 | 0.250 | 0.250 | -0.000 [-0.041, +0.041] | 0 / 1 | +0.016 | +0.019 |
| wavlm10_gates_mlp | real+conv1_plain | 0.316 | 0.250 | +0.066 [+0.003, +0.128] | 4 / 2 | +0.062 | +0.059 |
| wavlm10_gates_mlp | real+conv5_f0 | 0.253 | 0.250 | +0.003 [-0.053, +0.056] | 2 / 1 | +0.050 | +0.027 |
| wavlm10_gates_mlp | real+conv5_plain | 0.319 | 0.250 | +0.069 [+0.000, +0.141] | 7 / 1 | +0.078 | +0.067 |
| wavlm10_gates_mlp | real_only_aug30 | 0.262 | 0.250 | +0.013 [-0.038, +0.072] | 2 / 0 | -0.050 | +0.006 |
| wavlm8_gates_lr | conv5_only_f0 | 0.297 | 0.328 | -0.031 [-0.172, +0.109] | 9 / 11 | +0.094 | +0.062 |
| wavlm8_gates_lr | conv5_only_plain | 0.250 | 0.328 | -0.078 [-0.203, +0.047] | 6 / 11 | +0.188 | +0.038 |
| wavlm8_gates_lr | real+conv1_f0 | 0.359 | 0.328 | +0.031 [-0.047, +0.125] | 5 / 3 | +0.094 | +0.062 |
| wavlm8_gates_lr | real+conv1_plain | 0.312 | 0.328 | -0.016 [-0.125, +0.094] | 6 / 7 | +0.172 | +0.064 |
| wavlm8_gates_lr | real+conv5_f0 | 0.312 | 0.328 | -0.016 [-0.141, +0.109] | 8 / 9 | +0.172 | +0.079 |
| wavlm8_gates_lr | real+conv5_plain | 0.297 | 0.328 | -0.031 [-0.141, +0.078] | 6 / 8 | +0.141 | +0.089 |
| wavlm8_gates_lr | real_only_aug30 | 0.344 | 0.328 | +0.016 [-0.078, +0.109] | 5 / 4 | +0.031 | +0.046 |

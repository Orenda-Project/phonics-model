| feature set | CV AUC all 188 | tiny | Piper | 95% CI (bootstrap over rows) |
|---|---|---|---|---|
| A flatness only: crest_f | 0.65 | 0.63 | 0.67 | 0.56-0.73 |
| B mel family: crest_f fine_f flux gv_t | 0.66 | 0.62 | 0.71 | 0.57-0.73 |
| C pitch family: f0_micro f0_res dist_f0_std | 0.63 | 0.56 | 0.71 | 0.54-0.71 |
| D buzz family: hnr h4 | 0.58 | 0.58 | 0.57 | 0.48-0.66 |
| E B+C | 0.68 | 0.65 | 0.74 | 0.60-0.76 |
| F all | 0.63 | 0.61 | 0.67 | 0.56-0.71 |
| G crest_f + dist_f0_std + h4 | 0.66 | 0.62 | 0.71 | 0.58-0.73 |

Meter = 'G crest_f + dist_f0_std + h4' fitted on all 188 rows. Mean predicted P(robotic tick) per set (47 sounds unless noted); the owner's actual round 4 tick rate was tiny 0.50, Piper 0.55 (both models, old+new).

| set | n | meter mean P(robotic) | share of clips with P>0.5 |
|---|---|---|---|
| real_human | 23 | 0.47 | 0.35 |
| real_rc | 46 | 0.40 | 0.35 |
| cp_real_human | 23 | 0.49 | 0.39 |
| cp_real_rc | 46 | 0.42 | 0.41 |
| train_typ | 47 | 0.46 | 0.40 |
| cp_train_alice | 47 | 0.49 | 0.47 |
| t5 | 47 | 0.47 | 0.49 |
| piper_r5 | 47 | 0.58 | 0.74 |
| t6ctl | 47 | 0.44 | 0.43 |
| t6real | 47 | 0.43 | 0.38 |
| t6sharp | 47 | 0.51 | 0.55 |
| t6realsharp | 47 | 0.43 | 0.38 |
| t6jit20 | 47 | 0.47 | 0.47 |
| t6rsjit | 47 | 0.43 | 0.40 |
| piper_n667 | 47 | 0.53 | 0.57 |
| piper_n40 | 47 | 0.51 | 0.53 |
| piper_bg2 | 47 | 0.62 | 0.79 |

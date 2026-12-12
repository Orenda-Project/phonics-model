| row | all 47: top-1 | mean p | accept@10% | stops p b t d ck g j: top-1 | mean p | accept | ch: top-1 |
|---|---|---|---|---|---|---|---|
| real clips (T1, unseen) | 52% | 0.41 | 55% | 41% | 0.37 | 41% | 100% |
| Piper r2b (old, int8) | 60% | 0.48 | 57% | 14% | 0.10 | 14% | 0% |
| Piper r4 (stops x0.35 + gate) | 68% | 0.55 | 68% | 71% | 0.62 | 71% | 100% |
| tiny r3 Alice (old, Piper lengths) | 51% | 0.37 | 57% | 14% | 0.13 | 14% | 0% |
| tiny r3 Alice natural lengths | 62% | 0.42 | 62% | 43% | 0.24 | 29% | 100% |
| tiny r4 Alice (natural lengths) | 53% | 0.38 | 62% | 43% | 0.35 | 57% | 0% |
| tiny r3 v01 | 49% | 0.34 | 47% | 29% | 0.18 | 29% | 0% |
| tiny r4 v01 | 55% | 0.40 | 57% | 71% | 0.56 | 71% | 100% |
| tiny r3 v03 | 34% | 0.29 | 38% | 0% | 0.05 | 0% | 100% |
| tiny r4 v03 | 38% | 0.30 | 38% | 43% | 0.22 | 29% | 100% |
| tiny r3 v08 | 40% | 0.28 | 45% | 29% | 0.16 | 29% | 100% |
| tiny r4 v08 | 55% | 0.38 | 55% | 57% | 0.36 | 43% | 100% |
| tiny r4 Alice, stops at 0.45 s | 49% | 0.36 | 53% | 43% | 0.34 | 43% | 100% |

per stop, mean p(intended) (one clip per row and sound; real = T1 mean)

| row | p | b | t | d | ck | g | j | ph-ch |
|---|---|---|---|---|---|---|---|---|
| real clips (T1, unseen) | 0.48 | 0.32 | 0.43 | 0.32 | 0.42 | 0.31 | 0.40 | 0.95 |
| Piper r2b (old, int8) | 0.07 | 0.01 | 0.01 | 0.51 | 0.01 | 0.01 | 0.06 | 0.03 |
| Piper r4 (stops x0.35 + gate) | 0.85 | 0.01 | 0.89 | 0.94 | 0.83 | 0.00 | 0.84 | 0.92 |
| tiny r3 Alice (old, Piper lengths) | 0.01 | 0.02 | 0.71 | 0.01 | 0.09 | 0.03 | 0.06 | 0.03 |
| tiny r3 Alice natural lengths | 0.04 | 0.04 | 0.85 | 0.16 | 0.52 | 0.02 | 0.03 | 0.89 |
| tiny r4 Alice (natural lengths) | 0.41 | 0.20 | 0.91 | 0.27 | 0.02 | 0.01 | 0.65 | 0.15 |
| tiny r3 v01 | 0.57 | 0.09 | 0.37 | 0.02 | 0.06 | 0.01 | 0.15 | 0.29 |
| tiny r4 v01 | 0.72 | 0.76 | 0.90 | 0.71 | 0.10 | 0.00 | 0.74 | 0.91 |
| tiny r3 v03 | 0.01 | 0.01 | 0.19 | 0.01 | 0.01 | 0.02 | 0.08 | 0.92 |
| tiny r4 v03 | 0.52 | 0.05 | 0.81 | 0.02 | 0.01 | 0.01 | 0.08 | 0.92 |
| tiny r3 v08 | 0.06 | 0.45 | 0.11 | 0.02 | 0.01 | 0.02 | 0.43 | 0.94 |
| tiny r4 v08 | 0.82 | 0.62 | 0.71 | 0.02 | 0.11 | 0.01 | 0.20 | 0.92 |
| tiny r4 Alice, stops at 0.45 s | 0.00 | 0.94 | 0.84 | 0.00 | 0.03 | 0.57 | 0.02 | 0.18 |

quality (mean over clips; floor and hiss in dB re the clip's active level, lower = cleaner; naturalness = UTMOS22 1-5)

| row | n | naturalness | noise floor dB | edge level dB | hiss dB | HNR dB | 4-8k vs 0-4k dB |
|---|---|---|---|---|---|---|---|
| real human (41) | 41 | 1.91 | -27 | -27 | -50 | 17.7 | -26.0 |
| real ReadingCraft (47) | 47 | 1.94 | -43 | -48 | -60 | 17.3 | -31.8 |
| r3 vocoder copy of real human | 41 | 1.37 | -28 | -28 | -50 | 20.2 | -26.4 |
| r3 vocoder copy of real ReadingCraft | 47 | 1.40 | -44 | -50 | -59 | 20.3 | -32.1 |
| pretrained Vocos copy human (13.5M params, reference only) | 41 | 1.57 | -25 | -25 | -48 | 15.4 | -25.6 |
| pretrained Vocos copy ReadingCraft | 47 | 1.60 | -40 | -44 | -57 | 14.8 | -31.5 |
| Piper r2b int8 (old) | 47 | 1.76 | -39 | -39 | -58 | 13.3 | -24.4 |
| Piper r2b fp32 | 47 | 1.71 | -37 | -37 | -58 | 13.9 | -24.1 |
| Piper r1 fp32 calm | 47 | 1.93 | -39 | -41 | -59 | 13.8 | -24.2 |
| Piper r4 | 47 | 1.67 | -60 | -62 | -70 | 13.0 | -25.3 |
| tiny r3 Alice (old) | 47 | 1.37 | -38 | -42 | -57 | 18.9 | -30.6 |
| tiny r4 Alice | 47 | 1.37 | -46 | -46 | -62 | 18.5 | -31.7 |
| tiny r4 v01 | 47 | 1.38 | -44 | -45 | -62 | 17.6 | -31.2 |

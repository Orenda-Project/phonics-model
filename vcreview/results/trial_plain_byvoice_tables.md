### Per-model summary (medians over clips)

| measure | Seed-VC 22k / p225 | Seed-VC 22k / p232 | Seed-VC 22k / p276 | Seed-VC 22k / p299 | Seed-VC 22k / p334 | Seed-VC 22k / p345 |
|---|---|---|---|---|---|---|
| clips | 88 | 88 | 88 | 88 | 88 | 88 |
| loud part (within 20 dB of the peak), converted / source, median | 1.00 | 1.04 | 1.02 | 1.03 | 1.14 | 1.26 |
| loud part ratio, 10th to 90th percentile | 0.95 to 1.26 | 0.98 to 1.37 | 0.96 to 1.26 | 0.95 to 1.43 | 0.99 to 1.83 | 1.00 to 1.95 |
| clips whose loud part is longer by more than 25 percent | 10 | 13 | 10 | 12 | 38 | 46 |
| clips whose loud part is shorter by more than 25 percent | 2 | 2 | 1 | 2 | 0 | 1 |
| with the gates' 35 dB rule (adds quiet pre/post noise), converted / source | 1.17 | 1.38 | 1.42 | 1.48 | 1.56 | 1.50 |
| quiet floor, dB below peak (10th percentile of frames): source | -39 | -39 | -39 | -39 | -39 | -39 |
| quiet floor, dB below peak: converted | -40 | -40 | -37 | -37 | -31 | -33 |
| source lead silence s (35 dB rule; input had a 0.15 s pad) | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 |
| converted lead silence s (35 dB rule) | 0.040 | 0.032 | 0.030 | 0.030 | 0.030 | 0.030 |
| source trail silence s | 0.040 | 0.040 | 0.040 | 0.040 | 0.040 | 0.040 |
| converted trail silence s | 0.080 | 0.047 | 0.040 | 0.035 | 0.004 | 0.026 |
| DTW distance own source (phoneme posteriors) | 0.0210 | 0.0242 | 0.0203 | 0.0199 | 0.0204 | 0.0214 |
| DTW distance to sources of other sounds (median) | 0.0404 | 0.0441 | 0.0419 | 0.0390 | 0.0414 | 0.0437 |
| ratio own / other (0 = same, 1 = as far as another sound) | 0.51 | 0.61 | 0.47 | 0.54 | 0.51 | 0.55 |
| own source is the closest of all sources (rank 1) | 37 of 88 | 34 of 88 | 38 of 88 | 36 of 88 | 29 of 88 | 31 of 88 |
| own source in the closest 5 | 59 of 88 | 50 of 88 | 56 of 88 | 58 of 88 | 57 of 88 | 56 of 88 |
| Jensen-Shannon, phones heard: own source | 0.159 | 0.206 | 0.140 | 0.148 | 0.170 | 0.163 |
| Jensen-Shannon, phones heard: other sounds | 0.402 | 0.409 | 0.394 | 0.416 | 0.399 | 0.412 |
| mean drift score (higher = more drift; see formula) | 0.58 | 0.61 | 0.63 | 0.59 | 0.71 | 0.71 |

### Fricatives (s, f, sh, th, v, z, zh, th-voiced, h): source -> converted, medians

| model | n | COG Hz src | COG Hz conv | HF>3k share src | conv | voiced frac src | conv | voiced sounds (v z zh th-v) conv voiced < 0.5 | voiced sounds: HF>3k share up by > 0.15 (more hiss) | unvoiced sounds (s f sh th h): conv voiced > 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Seed-VC 22k / p225 | 17 | 2482 | 2254 | 0.28 | 0.30 | 0.00 | 0.29 | 0 of 6 (src: 0) | 1 of 6 | 1 of 11 (src: 0) |
| Seed-VC 22k / p232 | 17 | 2482 | 2465 | 0.28 | 0.31 | 0.00 | 0.12 | 1 of 6 (src: 0) | 2 of 6 | 0 of 11 (src: 0) |
| Seed-VC 22k / p276 | 17 | 2482 | 3485 | 0.28 | 0.52 | 0.00 | 0.14 | 1 of 6 (src: 0) | 3 of 6 | 0 of 11 (src: 0) |
| Seed-VC 22k / p299 | 17 | 2482 | 3957 | 0.28 | 0.59 | 0.00 | 0.13 | 1 of 6 (src: 0) | 2 of 6 | 0 of 11 (src: 0) |
| Seed-VC 22k / p334 | 17 | 2482 | 1723 | 0.28 | 0.23 | 0.00 | 0.16 | 1 of 6 (src: 0) | 1 of 6 | 0 of 11 (src: 0) |
| Seed-VC 22k / p345 | 17 | 2482 | 1529 | 0.28 | 0.15 | 0.00 | 0.22 | 1 of 6 (src: 0) | 1 of 6 | 0 of 11 (src: 0) |

### Sound v and z, every clip (src -> conv)

| clip | model | voiced frac | HF>3k share | COG Hz | tail HF>3k | loud part s |
|---|---|---|---|---|---|---|
| V_1_hu__plain_p225 | Seed-VC 22k / p225 | 0.96 -> 0.56 | 0.01 -> 0.40 | 287 -> 3608 | 0.00 -> 0.00 | 0.45 -> 0.49 |
| V_1_hu__plain_p232 | Seed-VC 22k / p232 | 0.96 -> 0.27 | 0.01 -> 0.60 | 287 -> 3426 | 0.00 -> 0.38 | 0.45 -> 0.38 |
| V_1_hu__plain_p276 | Seed-VC 22k / p276 | 0.96 -> 0.05 | 0.01 -> 0.93 | 287 -> 8929 | 0.00 -> 0.83 | 0.45 -> 0.40 |
| V_1_hu__plain_p299 | Seed-VC 22k / p299 | 0.96 -> 0.05 | 0.01 -> 0.86 | 287 -> 7754 | 0.00 -> 0.00 | 0.45 -> 0.57 |
| V_1_hu__plain_p334 | Seed-VC 22k / p334 | 0.96 -> 0.16 | 0.01 -> 0.33 | 287 -> 2336 | 0.00 -> 0.00 | 0.45 -> 0.68 |
| V_1_hu__plain_p345 | Seed-VC 22k / p345 | 0.96 -> 0.22 | 0.01 -> 0.32 | 287 -> 2014 | 0.00 -> 0.00 | 0.45 -> 0.68 |
| V_2_hu__plain_p225 | Seed-VC 22k / p225 | 1.00 -> 1.00 | 0.01 -> 0.00 | 331 -> 307 | 0.03 -> 0.00 | 0.50 -> 0.34 |
| V_2_hu__plain_p232 | Seed-VC 22k / p232 | 1.00 -> 0.89 | 0.01 -> 0.01 | 331 -> 272 | 0.03 -> 0.00 | 0.50 -> 0.35 |
| V_2_hu__plain_p276 | Seed-VC 22k / p276 | 1.00 -> 0.97 | 0.01 -> 0.01 | 331 -> 330 | 0.03 -> 0.00 | 0.50 -> 0.38 |
| V_2_hu__plain_p299 | Seed-VC 22k / p299 | 1.00 -> 0.93 | 0.01 -> 0.01 | 331 -> 346 | 0.03 -> 0.00 | 0.50 -> 0.41 |
| V_2_hu__plain_p334 | Seed-VC 22k / p334 | 1.00 -> 0.63 | 0.01 -> 0.00 | 331 -> 303 | 0.03 -> 0.00 | 0.50 -> 0.71 |
| V_2_hu__plain_p345 | Seed-VC 22k / p345 | 1.00 -> 0.58 | 0.01 -> 0.01 | 331 -> 264 | 0.03 -> 0.00 | 0.50 -> 0.67 |
| v_re__plain_p225 | Seed-VC 22k / p225 | 1.00 -> 0.98 | 0.01 -> 0.01 | 280 -> 292 | 0.02 -> 0.01 | 0.59 -> 0.57 |
| v_re__plain_p232 | Seed-VC 22k / p232 | 1.00 -> 0.89 | 0.01 -> 0.01 | 280 -> 272 | 0.02 -> 0.05 | 0.59 -> 0.61 |
| v_re__plain_p276 | Seed-VC 22k / p276 | 1.00 -> 0.93 | 0.01 -> 0.03 | 280 -> 480 | 0.02 -> 0.08 | 0.59 -> 0.59 |
| v_re__plain_p299 | Seed-VC 22k / p299 | 1.00 -> 0.93 | 0.01 -> 0.03 | 280 -> 498 | 0.02 -> 0.07 | 0.59 -> 0.60 |
| v_re__plain_p334 | Seed-VC 22k / p334 | 1.00 -> 0.82 | 0.01 -> 0.03 | 280 -> 571 | 0.02 -> 0.07 | 0.59 -> 0.66 |
| v_re__plain_p345 | Seed-VC 22k / p345 | 1.00 -> 0.90 | 0.01 -> 0.01 | 280 -> 295 | 0.02 -> 0.02 | 0.59 -> 0.69 |
| z_re__plain_p225 | Seed-VC 22k / p225 | 0.92 -> 0.94 | 0.06 -> 0.00 | 595 -> 403 | 0.10 -> 0.00 | 0.51 -> 0.49 |
| z_re__plain_p232 | Seed-VC 22k / p232 | 0.92 -> 0.87 | 0.06 -> 0.01 | 595 -> 335 | 0.10 -> 0.05 | 0.51 -> 0.52 |
| z_re__plain_p276 | Seed-VC 22k / p276 | 0.92 -> 0.96 | 0.06 -> 0.02 | 595 -> 466 | 0.10 -> 0.05 | 0.51 -> 0.49 |
| z_re__plain_p299 | Seed-VC 22k / p299 | 0.92 -> 0.94 | 0.06 -> 0.01 | 595 -> 436 | 0.10 -> 0.03 | 0.51 -> 0.51 |
| z_re__plain_p334 | Seed-VC 22k / p334 | 0.92 -> 0.85 | 0.06 -> 0.02 | 595 -> 426 | 0.10 -> 0.03 | 0.51 -> 0.56 |
| z_re__plain_p345 | Seed-VC 22k / p345 | 0.92 -> 0.78 | 0.06 -> 0.01 | 595 -> 261 | 0.10 -> 0.02 | 0.51 -> 0.55 |

### Stops and stop-like (p b t d k g j ch w y qu x): source -> converted

| model | n | burst rise dB src | conv | bursts present (>= 15 dB) src | conv | release s src | conv | vowel tail (voiced share of last 30%) src | conv | loud part s src | conv |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Seed-VC 22k / p225 | 25 | 32 | 22 | 24 | 22 | 0.22 | 0.21 | 1.00 | 1.00 | 0.23 | 0.24 |
| Seed-VC 22k / p232 | 25 | 32 | 21 | 24 | 24 | 0.22 | 0.24 | 1.00 | 0.62 | 0.23 | 0.28 |
| Seed-VC 22k / p276 | 25 | 32 | 24 | 24 | 25 | 0.22 | 0.22 | 1.00 | 0.75 | 0.23 | 0.25 |
| Seed-VC 22k / p299 | 25 | 32 | 23 | 24 | 25 | 0.22 | 0.23 | 1.00 | 0.75 | 0.23 | 0.24 |
| Seed-VC 22k / p334 | 25 | 32 | 25 | 24 | 25 | 0.22 | 0.39 | 1.00 | 0.33 | 0.23 | 0.35 |
| Seed-VC 22k / p345 | 25 | 32 | 26 | 24 | 25 | 0.22 | 0.39 | 1.00 | 0.57 | 0.23 | 0.37 |

(burst rise is the biggest 20 ms jump of the 5 ms energy curve; a continuous sound such as w or y can read high because of the lead-in from silence, so compare src with conv, not with the 15 dB rule.)

### Vowels: F1 / F2 at the midpoint (Hz, medians), and the shift beyond the model's own median shift

| model | n | F1 src | F1 conv | F2 src | F2 conv | median shift F1 (ratio) | median shift F2 | vowel clips with a residual above 15 percent in F1 or F2 |
|---|---|---|---|---|---|---|---|---|
| Seed-VC 22k / p225 | 29 | 614 | 564 | 1615 | 1471 | 0.91 | 0.87 | 13 of 29 |
| Seed-VC 22k / p232 | 29 | 614 | 594 | 1615 | 1538 | 0.95 | 0.94 | 7 of 29 |
| Seed-VC 22k / p276 | 29 | 614 | 714 | 1615 | 1654 | 1.13 | 1.08 | 17 of 29 |
| Seed-VC 22k / p299 | 29 | 614 | 708 | 1615 | 1605 | 1.14 | 1.02 | 8 of 29 |
| Seed-VC 22k / p334 | 29 | 614 | 601 | 1615 | 1523 | 0.98 | 0.94 | 14 of 29 |
| Seed-VC 22k / p345 | 29 | 614 | 582 | 1615 | 1492 | 0.91 | 0.95 | 9 of 29 |

### Fricatives, one row per sound and origin: COG Hz / HF>3k share / voiced fraction, source then converted (Seed-VC | Seed-VC f0 | Chatterbox)

| sound | origin | source | Seed-VC | Seed-VC f0 44k | Chatterbox VC |
|---|---|---|---|---|---|

### Vowel identity by formants (F1, F2 after removing the model's median shift): is the nearest source vowel the converted clip's own sound?

| model | vowel clips | nearest source vowel is own sound | mean log distance to own source | mean log distance to nearest other-sound source |
|---|---|---|---|---|
| Seed-VC 22k / p225 | 29 | 6 of 29 | 0.16 | 0.09 |
| Seed-VC 22k / p232 | 29 | 10 of 29 | 0.13 | 0.09 |
| Seed-VC 22k / p276 | 29 | 6 of 29 | 0.21 | 0.10 |
| Seed-VC 22k / p299 | 29 | 12 of 29 | 0.14 | 0.10 |
| Seed-VC 22k / p334 | 29 | 7 of 29 | 0.18 | 0.10 |
| Seed-VC 22k / p345 | 29 | 8 of 29 | 0.14 | 0.10 |

### Per sound: mean drift over the 6 takes (human + course, 3 models), worst 15, and the best 5

| sound | mean drift | takes | loud-part dur ratio median | content ratio median | worst take |
|---|---|---|---|---|---|
| cons-v | 1.42 | 18 | 1.03 | 0.91 | V_1_hu__plain_p276 |
| r-ure | 1.03 | 6 | 1.00 | 0.76 | ure_re__plain_p334 |
| digraph-th-voiced | 0.97 | 6 | 1.04 | 0.85 | th_v_re__plain_p276 |
| extra-qu | 0.96 | 12 | 1.70 | 0.47 | Q_1_hu__plain_p334 |
| cons-s | 0.92 | 18 | 1.18 | 0.66 | S_1_hu__plain_p345 |
| stop-p | 0.86 | 18 | 1.06 | 0.77 | P_1_hu__plain_p225 |
| short-e | 0.85 | 12 | 1.04 | 0.54 | e-short_re__plain_p276 |
| stop-ck | 0.83 | 24 | 1.15 | 0.93 | K_1_hu__plain_p276 |
| cons-h | 0.81 | 18 | 1.54 | 0.79 | h_re__plain_p345 |
| extra-x | 0.78 | 18 | 1.08 | 0.74 | X_1_hu__plain_p345 |
| short-i | 0.76 | 18 | 1.08 | 0.44 | I_1_hu__plain_p345 |
| long-o | 0.75 | 6 | 0.98 | 0.62 | o-long_re__plain_p225 |
| short-a | 0.72 | 12 | 1.00 | 0.40 | A_1_hu__plain_p276 |
| long-oo | 0.72 | 12 | 1.01 | 0.72 | u-long_re__plain_p225 |
| stop-t | 0.69 | 18 | 1.89 | 0.19 | T_2_hu__plain_p334 |
| ... | | | | | |
| cons-y | 0.29 | 18 | 1.05 | 0.31 | Y_1_hu__plain_p345 |
| short-o | 0.29 | 18 | 1.05 | 0.24 | O_2_hu__plain_p345 |
| r-ar | 0.28 | 6 | 0.99 | 0.18 | ar_re__plain_p334 |
| long-i | 0.26 | 6 | 0.97 | 0.20 | i-long_re__plain_p276 |
| stop-b | 0.23 | 12 | 1.07 | 0.13 | b_re__plain_p334 |

### Listen to these first: the 30 takes with the largest drift score (all models)

| rank | take id (studio) | file | sound | drift | loud-part duration x | content ratio | biggest part | critic p(src) -> p(conv) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0 | V_1_hu__plain_p276 | cons-v | 4.00 | 0.88 | 1.37 | cog 11.5 | n/a |
| 2 | 0 | V_1_hu__plain_p299 | cons-v | 3.89 | 1.26 | 1.35 | cog 11.0 | n/a |
| 3 | 0 | V_1_hu__plain_p232 | cons-v | 2.86 | 0.84 | 0.90 | cog 8.3 | n/a |
| 4 | 0 | V_1_hu__plain_p334 | cons-v | 2.57 | 1.51 | 0.96 | cog 7.0 | n/a |
| 5 | 0 | V_1_hu__plain_p225 | cons-v | 2.56 | 1.08 | 0.96 | cog 8.4 | n/a |
| 6 | 0 | V_1_hu__plain_p345 | cons-v | 2.48 | 1.51 | 1.08 | cog 6.5 | n/a |
| 7 | 0 | th_v_re__plain_p276 | digraph-th-voiced | 1.84 | 1.03 | 0.76 | cog 7.0 | n/a |
| 8 | 0 | S_1_hu__plain_p345 | cons-s | 1.71 | 1.47 | 1.20 | cog 3.3 | n/a |
| 9 | 0 | S_1_hu__plain_p334 | cons-s | 1.66 | 1.42 | 1.06 | cog 3.1 | n/a |
| 10 | 0 | F_2_hu__plain_p345 | cons-f | 1.64 | 1.14 | 0.71 | cog 4.8 | n/a |
| 11 | 0 | P_1_hu__plain_p225 | stop-p | 1.53 | 0.35 | 0.60 | duration 2.6 | n/a |
| 12 | 0 | e-short_re__plain_p276 | short-e | 1.52 | 1.02 | 0.80 | F2 4.4 | n/a |
| 13 | 0 | A_1_hu__plain_p276 | short-a | 1.50 | 1.00 | 0.57 | F2 4.2 | n/a |
| 14 | 0 | S_1_hu__plain_p232 | cons-s | 1.47 | 1.03 | 1.14 | cog 3.0 | n/a |
| 15 | 0 | Q_1_hu__plain_p334 | extra-qu | 1.47 | 2.63 | 0.33 | duration 2.4 | n/a |
| 16 | 0 | Q_1_hu__plain_p345 | extra-qu | 1.45 | 2.56 | 0.35 | duration 2.3 | n/a |
| 17 | 0 | S_1_hu__plain_p299 | cons-s | 1.34 | 1.41 | 1.17 | content 1.9 | n/a |
| 18 | 0 | qu_re__plain_p345 | extra-qu | 1.33 | 1.83 | 0.70 | duration 1.5 | n/a |
| 19 | 0 | X_1_hu__plain_p345 | extra-x | 1.32 | 1.51 | 0.97 | content 1.6 | n/a |
| 20 | 0 | ure_re__plain_p334 | r-ure | 1.27 | 1.05 | 0.79 | F2 2.3 | n/a |
| 21 | 0 | P_1_hu__plain_p276 | stop-p | 1.27 | 0.51 | 0.80 | tail_voiced 2.1 | n/a |
| 22 | 0 | S_2_hu__plain_p276 | cons-s | 1.26 | 1.15 | 0.69 | cog 2.9 | n/a |
| 23 | 0 | K_1_hu__plain_p276 | stop-ck | 1.26 | 0.98 | 1.08 | tail_voiced 2.5 | n/a |
| 24 | 0 | h_re__plain_p345 | cons-h | 1.26 | 2.32 | 0.42 | cog 2.2 | n/a |
| 25 | 0 | X_1_hu__plain_p334 | extra-x | 1.25 | 1.63 | 0.78 | content 1.3 | n/a |
| 26 | 0 | K_1_hu__plain_p225 | stop-ck | 1.24 | 0.98 | 1.15 | tail_voiced 2.5 | n/a |
| 27 | 0 | E_1_hu__plain_p345 | short-e | 1.24 | 2.60 | 0.71 | duration 2.4 | n/a |
| 28 | 0 | F_1_hu__plain_p334 | cons-f | 1.24 | 1.30 | 1.19 | cog 2.7 | n/a |
| 29 | 0 | R_1_hu__plain_p345 | cons-r | 1.24 | 1.39 | 0.99 | content 1.7 | n/a |
| 30 | 0 | P_1_hu__plain_p232 | stop-p | 1.24 | 0.32 | 0.54 | duration 2.8 | n/a |

### Phone strings heard by the phoneme recogniser (greedy), the 12 sounds for the listening page

| sound | origin | source | Seed-VC | Seed-VC f0 | Chatterbox VC |
|---|---|---|---|---|---|

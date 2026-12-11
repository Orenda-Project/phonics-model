### Per-model summary (medians over clips)

| measure | Seed-VC f0 44k / p225 | Seed-VC f0 44k / p232 | Seed-VC f0 44k / p276 | Seed-VC f0 44k / p299 | Seed-VC f0 44k / p334 | Seed-VC f0 44k / p345 |
|---|---|---|---|---|---|---|
| clips | 88 | 88 | 88 | 88 | 88 | 88 |
| loud part (within 20 dB of the peak), converted / source, median | 1.01 | 1.09 | 1.07 | 1.09 | 1.12 | 1.39 |
| loud part ratio, 10th to 90th percentile | 0.91 to 1.39 | 1.01 to 1.66 | 0.98 to 1.65 | 0.97 to 2.03 | 0.98 to 1.84 | 1.03 to 2.18 |
| clips whose loud part is longer by more than 25 percent | 12 | 31 | 25 | 34 | 34 | 54 |
| clips whose loud part is shorter by more than 25 percent | 3 | 0 | 1 | 0 | 0 | 0 |
| with the gates' 35 dB rule (adds quiet pre/post noise), converted / source | 1.15 | 1.27 | 1.24 | 1.27 | 1.29 | 1.35 |
| quiet floor, dB below peak (10th percentile of frames): source | -39 | -39 | -39 | -39 | -39 | -39 |
| quiet floor, dB below peak: converted | -41 | -38 | -40 | -39 | -38 | -36 |
| source lead silence s (35 dB rule; input had a 0.15 s pad) | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 | 0.025 |
| converted lead silence s (35 dB rule) | 0.035 | 0.035 | 0.030 | 0.030 | 0.030 | 0.030 |
| source trail silence s | 0.040 | 0.040 | 0.040 | 0.040 | 0.040 | 0.040 |
| converted trail silence s | 0.035 | 0.035 | 0.035 | 0.035 | 0.030 | 0.030 |
| DTW distance own source (phoneme posteriors) | 0.0221 | 0.0253 | 0.0219 | 0.0196 | 0.0192 | 0.0242 |
| DTW distance to sources of other sounds (median) | 0.0408 | 0.0486 | 0.0434 | 0.0420 | 0.0432 | 0.0401 |
| ratio own / other (0 = same, 1 = as far as another sound) | 0.49 | 0.54 | 0.55 | 0.48 | 0.52 | 0.57 |
| own source is the closest of all sources (rank 1) | 38 of 88 | 34 of 88 | 34 of 88 | 40 of 88 | 34 of 88 | 32 of 88 |
| own source in the closest 5 | 57 of 88 | 53 of 88 | 55 of 88 | 57 of 88 | 56 of 88 | 49 of 88 |
| Jensen-Shannon, phones heard: own source | 0.142 | 0.144 | 0.178 | 0.139 | 0.142 | 0.150 |
| Jensen-Shannon, phones heard: other sounds | 0.398 | 0.376 | 0.372 | 0.400 | 0.375 | 0.376 |
| mean drift score (higher = more drift; see formula) | 0.61 | 0.72 | 0.64 | 0.69 | 0.73 | 0.90 |

### Fricatives (s, f, sh, th, v, z, zh, th-voiced, h): source -> converted, medians

| model | n | COG Hz src | COG Hz conv | HF>3k share src | conv | voiced frac src | conv | voiced sounds (v z zh th-v) conv voiced < 0.5 | voiced sounds: HF>3k share up by > 0.15 (more hiss) | unvoiced sounds (s f sh th h): conv voiced > 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Seed-VC f0 44k / p225 | 17 | 2482 | 1289 | 0.28 | 0.10 | 0.00 | 0.19 | 0 of 6 (src: 0) | 0 of 6 | 0 of 11 (src: 0) |
| Seed-VC f0 44k / p232 | 17 | 2482 | 859 | 0.28 | 0.06 | 0.00 | 0.27 | 0 of 6 (src: 0) | 0 of 6 | 1 of 11 (src: 0) |
| Seed-VC f0 44k / p276 | 17 | 2482 | 1479 | 0.28 | 0.19 | 0.00 | 0.22 | 0 of 6 (src: 0) | 0 of 6 | 0 of 11 (src: 0) |
| Seed-VC f0 44k / p299 | 17 | 2482 | 1191 | 0.28 | 0.12 | 0.00 | 0.28 | 0 of 6 (src: 0) | 1 of 6 | 1 of 11 (src: 0) |
| Seed-VC f0 44k / p334 | 17 | 2482 | 757 | 0.28 | 0.06 | 0.00 | 0.28 | 0 of 6 (src: 0) | 0 of 6 | 1 of 11 (src: 0) |
| Seed-VC f0 44k / p345 | 17 | 2482 | 308 | 0.28 | 0.02 | 0.00 | 0.26 | 0 of 6 (src: 0) | 0 of 6 | 0 of 11 (src: 0) |

### Sound v and z, every clip (src -> conv)

| clip | model | voiced frac | HF>3k share | COG Hz | tail HF>3k | loud part s |
|---|---|---|---|---|---|---|
| V_1_hu__f0_p225 | Seed-VC f0 44k / p225 | 0.96 -> 0.97 | 0.01 -> 0.05 | 287 -> 596 | 0.00 -> 0.00 | 0.45 -> 0.38 |
| V_1_hu__f0_p232 | Seed-VC f0 44k / p232 | 0.96 -> 0.67 | 0.01 -> 0.05 | 287 -> 412 | 0.00 -> 0.00 | 0.45 -> 0.51 |
| V_1_hu__f0_p276 | Seed-VC f0 44k / p276 | 0.96 -> 0.78 | 0.01 -> 0.06 | 287 -> 744 | 0.00 -> 0.00 | 0.45 -> 0.49 |
| V_1_hu__f0_p299 | Seed-VC f0 44k / p299 | 0.96 -> 0.71 | 0.01 -> 0.06 | 287 -> 684 | 0.00 -> 0.00 | 0.45 -> 0.52 |
| V_1_hu__f0_p334 | Seed-VC f0 44k / p334 | 0.96 -> 0.69 | 0.01 -> 0.04 | 287 -> 450 | 0.00 -> 0.00 | 0.45 -> 0.51 |
| V_1_hu__f0_p345 | Seed-VC f0 44k / p345 | 0.96 -> 0.65 | 0.01 -> 0.02 | 287 -> 287 | 0.00 -> 0.00 | 0.45 -> 0.52 |
| V_2_hu__f0_p225 | Seed-VC f0 44k / p225 | 1.00 -> 0.97 | 0.01 -> 0.00 | 331 -> 252 | 0.03 -> 0.00 | 0.50 -> 0.34 |
| V_2_hu__f0_p232 | Seed-VC f0 44k / p232 | 1.00 -> 0.85 | 0.01 -> 0.00 | 331 -> 218 | 0.03 -> 0.00 | 0.50 -> 0.39 |
| V_2_hu__f0_p276 | Seed-VC f0 44k / p276 | 1.00 -> 0.97 | 0.01 -> 0.00 | 331 -> 267 | 0.03 -> 0.00 | 0.50 -> 0.34 |
| V_2_hu__f0_p299 | Seed-VC f0 44k / p299 | 1.00 -> 0.75 | 0.01 -> 0.00 | 331 -> 225 | 0.03 -> 0.06 | 0.50 -> 0.52 |
| V_2_hu__f0_p334 | Seed-VC f0 44k / p334 | 1.00 -> 0.69 | 0.01 -> 0.01 | 331 -> 290 | 0.03 -> 0.03 | 0.50 -> 0.52 |
| V_2_hu__f0_p345 | Seed-VC f0 44k / p345 | 1.00 -> 0.68 | 0.01 -> 0.00 | 331 -> 183 | 0.03 -> 0.01 | 0.50 -> 0.57 |
| v_re__f0_p225 | Seed-VC f0 44k / p225 | 1.00 -> 0.93 | 0.01 -> 0.00 | 280 -> 258 | 0.02 -> 0.00 | 0.59 -> 0.57 |
| v_re__f0_p232 | Seed-VC f0 44k / p232 | 1.00 -> 0.91 | 0.01 -> 0.00 | 280 -> 246 | 0.02 -> 0.01 | 0.59 -> 0.64 |
| v_re__f0_p276 | Seed-VC f0 44k / p276 | 1.00 -> 0.97 | 0.01 -> 0.00 | 280 -> 270 | 0.02 -> 0.01 | 0.59 -> 0.57 |
| v_re__f0_p299 | Seed-VC f0 44k / p299 | 1.00 -> 0.91 | 0.01 -> 0.00 | 280 -> 266 | 0.02 -> 0.01 | 0.59 -> 0.67 |
| v_re__f0_p334 | Seed-VC f0 44k / p334 | 1.00 -> 0.85 | 0.01 -> 0.00 | 280 -> 311 | 0.02 -> 0.01 | 0.59 -> 0.67 |
| v_re__f0_p345 | Seed-VC f0 44k / p345 | 1.00 -> 0.88 | 0.01 -> 0.00 | 280 -> 179 | 0.02 -> 0.01 | 0.59 -> 0.67 |
| z_re__f0_p225 | Seed-VC f0 44k / p225 | 0.92 -> 0.96 | 0.06 -> 0.00 | 595 -> 326 | 0.10 -> 0.01 | 0.51 -> 0.51 |
| z_re__f0_p232 | Seed-VC f0 44k / p232 | 0.92 -> 0.98 | 0.06 -> 0.00 | 595 -> 296 | 0.10 -> 0.01 | 0.51 -> 0.52 |
| z_re__f0_p276 | Seed-VC f0 44k / p276 | 0.92 -> 0.92 | 0.06 -> 0.00 | 595 -> 350 | 0.10 -> 0.03 | 0.51 -> 0.52 |
| z_re__f0_p299 | Seed-VC f0 44k / p299 | 0.92 -> 0.98 | 0.06 -> 0.01 | 595 -> 356 | 0.10 -> 0.03 | 0.51 -> 0.52 |
| z_re__f0_p334 | Seed-VC f0 44k / p334 | 0.92 -> 0.94 | 0.06 -> 0.01 | 595 -> 379 | 0.10 -> 0.02 | 0.51 -> 0.52 |
| z_re__f0_p345 | Seed-VC f0 44k / p345 | 0.92 -> 0.96 | 0.06 -> 0.00 | 595 -> 204 | 0.10 -> 0.00 | 0.51 -> 0.52 |

### Stops and stop-like (p b t d k g j ch w y qu x): source -> converted

| model | n | burst rise dB src | conv | bursts present (>= 15 dB) src | conv | release s src | conv | vowel tail (voiced share of last 30%) src | conv | loud part s src | conv |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Seed-VC f0 44k / p225 | 25 | 32 | 24 | 24 | 24 | 0.22 | 0.26 | 1.00 | 1.00 | 0.23 | 0.26 |
| Seed-VC f0 44k / p232 | 25 | 32 | 25 | 24 | 25 | 0.22 | 0.30 | 1.00 | 0.90 | 0.23 | 0.33 |
| Seed-VC f0 44k / p276 | 25 | 32 | 25 | 24 | 25 | 0.22 | 0.30 | 1.00 | 0.92 | 0.23 | 0.31 |
| Seed-VC f0 44k / p299 | 25 | 32 | 24 | 24 | 25 | 0.22 | 0.38 | 1.00 | 1.00 | 0.23 | 0.35 |
| Seed-VC f0 44k / p334 | 25 | 32 | 27 | 24 | 25 | 0.22 | 0.36 | 1.00 | 0.50 | 0.23 | 0.34 |
| Seed-VC f0 44k / p345 | 25 | 32 | 29 | 24 | 25 | 0.22 | 0.39 | 1.00 | 0.00 | 0.23 | 0.39 |

(burst rise is the biggest 20 ms jump of the 5 ms energy curve; a continuous sound such as w or y can read high because of the lead-in from silence, so compare src with conv, not with the 15 dB rule.)

### Vowels: F1 / F2 at the midpoint (Hz, medians), and the shift beyond the model's own median shift

| model | n | F1 src | F1 conv | F2 src | F2 conv | median shift F1 (ratio) | median shift F2 | vowel clips with a residual above 15 percent in F1 or F2 |
|---|---|---|---|---|---|---|---|---|
| Seed-VC f0 44k / p225 | 29 | 614 | 523 | 1615 | 1365 | 0.88 | 0.89 | 15 of 29 |
| Seed-VC f0 44k / p232 | 29 | 614 | 569 | 1615 | 1500 | 0.94 | 0.94 | 11 of 29 |
| Seed-VC f0 44k / p276 | 29 | 614 | 695 | 1615 | 1680 | 1.09 | 1.08 | 14 of 29 |
| Seed-VC f0 44k / p299 | 29 | 614 | 705 | 1615 | 1648 | 1.08 | 1.03 | 9 of 29 |
| Seed-VC f0 44k / p334 | 29 | 614 | 541 | 1615 | 1493 | 0.91 | 0.95 | 14 of 29 |
| Seed-VC f0 44k / p345 | 29 | 614 | 517 | 1615 | 1503 | 0.85 | 0.90 | 12 of 29 |

### Fricatives, one row per sound and origin: COG Hz / HF>3k share / voiced fraction, source then converted (Seed-VC | Seed-VC f0 | Chatterbox)

| sound | origin | source | Seed-VC | Seed-VC f0 44k | Chatterbox VC |
|---|---|---|---|---|---|

### Vowel identity by formants (F1, F2 after removing the model's median shift): is the nearest source vowel the converted clip's own sound?

| model | vowel clips | nearest source vowel is own sound | mean log distance to own source | mean log distance to nearest other-sound source |
|---|---|---|---|---|
| Seed-VC f0 44k / p225 | 29 | 3 of 29 | 0.19 | 0.07 |
| Seed-VC f0 44k / p232 | 29 | 9 of 29 | 0.15 | 0.09 |
| Seed-VC f0 44k / p276 | 29 | 7 of 29 | 0.19 | 0.11 |
| Seed-VC f0 44k / p299 | 29 | 13 of 29 | 0.13 | 0.10 |
| Seed-VC f0 44k / p334 | 29 | 6 of 29 | 0.16 | 0.10 |
| Seed-VC f0 44k / p345 | 29 | 5 of 29 | 0.16 | 0.08 |

### Per sound: mean drift over the 6 takes (human + course, 3 models), worst 15, and the best 5

| sound | mean drift | takes | loud-part dur ratio median | content ratio median | worst take |
|---|---|---|---|---|---|
| cons-s | 1.73 | 18 | 1.30 | 0.43 | S_2_hu__f0_p345 |
| cons-f | 1.69 | 18 | 1.08 | 0.74 | F_1_hu__f0_p345 |
| cons-h | 1.38 | 18 | 1.75 | 0.54 | h_re__f0_p345 |
| extra-qu | 1.11 | 12 | 1.73 | 0.51 | Q_1_hu__f0_p334 |
| r-ure | 1.06 | 6 | 1.06 | 0.63 | ure_re__f0_p232 |
| short-i | 1.02 | 18 | 1.43 | 0.73 | I_1_hu__f0_p299 |
| short-e | 0.92 | 12 | 1.00 | 0.83 | E_1_hu__f0_p345 |
| stop-p | 0.85 | 18 | 1.32 | 1.00 | p_re__f0_p299 |
| extra-x | 0.83 | 18 | 1.32 | 0.70 | X_1_hu__f0_p345 |
| r-ear | 0.81 | 6 | 1.05 | 0.73 | ear_re__f0_p276 |
| short-a | 0.81 | 12 | 1.10 | 0.36 | A_1_hu__f0_p276 |
| cons-z | 0.79 | 6 | 1.01 | 0.81 | z_re__f0_p345 |
| stop-j | 0.79 | 6 | 1.73 | 0.82 | j_re__f0_p345 |
| stop-ck | 0.77 | 24 | 1.33 | 0.78 | K_1_hu__f0_p276 |
| ow-ou | 0.77 | 6 | 1.00 | 0.79 | ow_re__f0_p232 |
| ... | | | | | |
| cons-w | 0.32 | 12 | 1.04 | 0.48 | W_1_hu__f0_p345 |
| r-ar | 0.30 | 6 | 1.01 | 0.24 | ar_re__f0_p232 |
| cons-y | 0.30 | 18 | 1.04 | 0.35 | y_re__f0_p334 |
| short-o | 0.29 | 18 | 1.02 | 0.27 | O_1_hu__f0_p225 |
| stop-b | 0.26 | 12 | 1.01 | 0.25 | B_1_hu__f0_p345 |

### Listen to these first: the 30 takes with the largest drift score (all models)

| rank | take id (studio) | file | sound | drift | loud-part duration x | content ratio | biggest part | critic p(src) -> p(conv) |
|---|---|---|---|---|---|---|---|---|
| 1 | 0 | S_2_hu__f0_p345 | cons-s | 3.29 | 1.42 | 0.15 | cog 12.2 | n/a |
| 2 | 0 | F_1_hu__f0_p345 | cons-f | 2.93 | 1.09 | 1.16 | cog 10.1 | n/a |
| 3 | 0 | S_2_hu__f0_p334 | cons-s | 2.90 | 1.45 | 0.19 | cog 9.8 | n/a |
| 4 | 0 | S_2_hu__f0_p299 | cons-s | 2.86 | 1.45 | 0.35 | cog 9.6 | n/a |
| 5 | 0 | F_1_hu__f0_p232 | cons-f | 2.71 | 1.08 | 1.05 | cog 9.2 | n/a |
| 6 | 0 | S_2_hu__f0_p232 | cons-s | 2.55 | 1.44 | 0.33 | cog 8.2 | n/a |
| 7 | 0 | F_1_hu__f0_p334 | cons-f | 2.42 | 1.04 | 1.05 | cog 7.9 | n/a |
| 8 | 0 | F_1_hu__f0_p299 | cons-f | 2.40 | 1.02 | 1.06 | cog 7.8 | n/a |
| 9 | 0 | h_re__f0_p345 | cons-h | 2.33 | 2.27 | 0.59 | cog 6.7 | n/a |
| 10 | 0 | F_1_hu__f0_p225 | cons-f | 2.32 | 1.05 | 1.21 | cog 7.0 | n/a |
| 11 | 0 | H_1_hu__f0_p345 | cons-h | 2.28 | 1.75 | 1.61 | cog 6.2 | n/a |
| 12 | 0 | S_1_hu__f0_p345 | cons-s | 2.24 | 1.33 | 0.99 | cog 5.6 | n/a |
| 13 | 0 | S_1_hu__f0_p334 | cons-s | 2.11 | 1.30 | 0.85 | cog 5.2 | n/a |
| 14 | 0 | F_1_hu__f0_p276 | cons-f | 2.09 | 1.08 | 0.81 | cog 6.8 | n/a |
| 15 | 0 | S_1_hu__f0_p232 | cons-s | 2.05 | 1.26 | 0.66 | cog 5.3 | n/a |
| 16 | 0 | F_2_hu__f0_p345 | cons-f | 1.95 | 1.04 | 0.74 | cog 7.0 | n/a |
| 17 | 0 | H_2_hu__f0_p345 | cons-h | 1.93 | 1.63 | 0.31 | cog 6.4 | n/a |
| 18 | 0 | S_1_hu__f0_p299 | cons-s | 1.92 | 1.29 | 0.90 | cog 4.4 | n/a |
| 19 | 0 | f_re__f0_p345 | cons-f | 1.90 | 1.37 | 0.21 | cog 5.6 | n/a |
| 20 | 0 | S_1_hu__f0_p225 | cons-s | 1.71 | 1.26 | 0.68 | cog 3.8 | n/a |
| 21 | 0 | f_re__f0_p232 | cons-f | 1.64 | 1.40 | 0.18 | cog 4.5 | n/a |
| 22 | 0 | f_re__f0_p334 | cons-f | 1.61 | 1.35 | 0.13 | cog 4.5 | n/a |
| 23 | 0 | H_1_hu__f0_p334 | cons-h | 1.60 | 1.75 | 1.51 | cog 3.2 | n/a |
| 24 | 0 | Q_1_hu__f0_p334 | extra-qu | 1.59 | 2.30 | 0.67 | duration 2.1 | n/a |
| 25 | 0 | R_2_hu__f0_p345 | cons-r | 1.54 | 1.94 | 0.87 | duration 1.6 | n/a |
| 26 | 0 | Q_1_hu__f0_p345 | extra-qu | 1.52 | 2.67 | 0.37 | duration 2.4 | n/a |
| 27 | 0 | I_1_hu__f0_p299 | short-i | 1.52 | 1.97 | 1.08 | F1 2.1 | n/a |
| 28 | 0 | h_re__f0_p232 | cons-h | 1.50 | 2.24 | 0.49 | cog 3.1 | n/a |
| 29 | 0 | h_re__f0_p334 | cons-h | 1.50 | 2.24 | 0.47 | cog 3.0 | n/a |
| 30 | 0 | E_1_hu__f0_p345 | short-e | 1.49 | 2.60 | 0.83 | duration 2.4 | n/a |

### Phone strings heard by the phoneme recogniser (greedy), the 12 sounds for the listening page

| sound | origin | source | Seed-VC | Seed-VC f0 | Chatterbox VC |
|---|---|---|---|---|---|

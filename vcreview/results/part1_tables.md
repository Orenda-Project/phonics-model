### Per-model summary (medians over clips)

| measure | Seed-VC | Seed-VC f0 44k | Chatterbox VC |
|---|---|---|---|
| clips | 70 | 70 | 70 |
| loud part (within 20 dB of the peak), converted / source, median | 1.03 | 1.01 | 0.97 |
| loud part ratio, 10th to 90th percentile | 0.96 to 1.17 | 0.95 to 1.13 | 0.89 to 1.51 |
| clips whose loud part is longer by more than 25 percent | 4 | 4 | 9 |
| clips whose loud part is shorter by more than 25 percent | 1 | 2 | 0 |
| with the gates' 35 dB rule (adds quiet pre/post noise), converted / source | 1.01 | 1.01 | 0.97 |
| quiet floor, dB below peak (10th percentile of frames): source | -166 | -166 | -166 |
| quiet floor, dB below peak: converted | -168 | -168 | -165 |
| start artifact: loudest level in the first 100 ms, dB re peak, source | -166 | -166 | -166 |
| start artifact: converted (median) | -22 | -30 | -62 |
| converted clips whose first 100 ms is louder than -40 dB re peak | 70 of 70 | 67 of 70 | 6 of 70 |
| converted clips whose first 100 ms is louder than -25 dB re peak | 60 of 70 | 12 of 70 | 0 of 70 |
| source lead silence s (35 dB rule; input had a 0.15 s pad) | 0.175 | 0.175 | 0.175 |
| converted lead silence s (35 dB rule) | 0.180 | 0.185 | 0.175 |
| source trail silence s | 0.188 | 0.188 | 0.188 |
| converted trail silence s | 0.177 | 0.168 | 0.211 |
| DTW distance own source (phoneme posteriors) | 0.0185 | 0.0162 | 0.0221 |
| DTW distance to sources of other sounds (median) | 0.0454 | 0.0438 | 0.0453 |
| ratio own / other (0 = same, 1 = as far as another sound) | 0.42 | 0.41 | 0.48 |
| own source is the closest of all sources (rank 1) | 22 of 70 | 30 of 70 | 28 of 70 |
| own source in the closest 5 | 45 of 70 | 46 of 70 | 46 of 70 |
| Jensen-Shannon, phones heard: own source | 0.159 | 0.130 | 0.149 |
| Jensen-Shannon, phones heard: other sounds | 0.421 | 0.396 | 0.426 |
| mean drift score (higher = more drift; see formula) | 0.72 | 0.64 | 0.65 |
| critic p(intended), source | 0.285 | 0.285 | 0.285 |
| critic p(intended), converted | 0.268 | 0.275 | 0.208 |
| critic top-1 correct, source | 33% | 33% | 33% |
| critic top-1 correct, converted | 26% | 28% | 24% |
| critic: clips scored (sound known to the critic) | 46 | 46 | 46 |

### Fricatives (s, f, sh, th, v, z, zh, th-voiced, h): source -> converted, medians

| model | n | COG Hz src | COG Hz conv | HF>3k share src | conv | voiced frac src | conv | voiced sounds (v z zh th-v) conv voiced < 0.5 | voiced sounds: HF>3k share up by > 0.15 (more hiss) | unvoiced sounds (s f sh th h): conv voiced > 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Seed-VC | 13 | 2584 | 4501 | 0.38 | 0.71 | 0.00 | 0.00 | 1 of 5 (src: 0) | 3 of 5 | 0 of 8 (src: 0) |
| Seed-VC f0 44k | 13 | 2584 | 2293 | 0.38 | 0.25 | 0.00 | 0.25 | 0 of 5 (src: 0) | 1 of 5 | 1 of 8 (src: 0) |
| Chatterbox VC | 13 | 2584 | 1130 | 0.38 | 0.13 | 0.00 | 0.39 | 0 of 5 (src: 0) | 0 of 5 | 1 of 8 (src: 0) |

### Sound v and z, every clip (src -> conv)

| clip | model | voiced frac | HF>3k share | COG Hz | tail HF>3k | loud part s |
|---|---|---|---|---|---|---|
| human-cons-v__cbvc | Chatterbox VC | 0.95 -> 0.86 | 0.01 -> 0.00 | 287 -> 281 | 0.00 -> 0.01 | 0.40 -> 0.35 |
| human-cons-v__seed | Seed-VC | 0.95 -> 0.26 | 0.01 -> 0.71 | 287 -> 6369 | 0.00 -> 0.62 | 0.40 -> 0.37 |
| human-cons-v__seedf0 | Seed-VC f0 44k | 0.95 -> 0.95 | 0.01 -> 0.25 | 287 -> 2293 | 0.00 -> 0.07 | 0.40 -> 0.38 |
| rc-v__cbvc | Chatterbox VC | 1.00 -> 0.98 | 0.01 -> 0.00 | 280 -> 333 | 0.02 -> 0.00 | 0.59 -> 0.57 |
| rc-v__seed | Seed-VC | 1.00 -> 0.88 | 0.01 -> 0.05 | 280 -> 695 | 0.02 -> 0.14 | 0.59 -> 0.60 |
| rc-v__seedf0 | Seed-VC f0 44k | 1.00 -> 0.98 | 0.01 -> 0.00 | 280 -> 300 | 0.02 -> 0.01 | 0.59 -> 0.62 |
| rc-z__cbvc | Chatterbox VC | 0.92 -> 0.96 | 0.06 -> 0.00 | 597 -> 303 | 0.10 -> 0.00 | 0.51 -> 0.49 |
| rc-z__seed | Seed-VC | 0.92 -> 0.87 | 0.06 -> 0.11 | 597 -> 1071 | 0.10 -> 0.30 | 0.51 -> 0.52 |
| rc-z__seedf0 | Seed-VC f0 44k | 0.92 -> 0.98 | 0.06 -> 0.01 | 597 -> 437 | 0.10 -> 0.02 | 0.51 -> 0.49 |

### Stops and stop-like (p b t d k g j ch w y qu x): source -> converted

| model | n | burst rise dB src | conv | bursts present (>= 15 dB) src | conv | release s src | conv | vowel tail (voiced share of last 30%) src | conv | loud part s src | conv |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Seed-VC | 18 | 35 | 38 | 18 | 18 | 0.18 | 0.20 | 0.96 | 0.92 | 0.21 | 0.26 |
| Seed-VC f0 44k | 18 | 35 | 38 | 18 | 18 | 0.18 | 0.20 | 0.96 | 1.00 | 0.21 | 0.23 |
| Chatterbox VC | 18 | 35 | 35 | 18 | 18 | 0.18 | 0.21 | 0.96 | 0.85 | 0.21 | 0.28 |

(burst rise is the biggest 20 ms jump of the 5 ms energy curve; a continuous sound such as w or y can read high because of the lead-in from silence, so compare src with conv, not with the 15 dB rule.)

### Vowels: F1 / F2 at the midpoint (Hz, medians), and the shift beyond the model's own median shift

| model | n | F1 src | F1 conv | F2 src | F2 conv | median shift F1 (ratio) | median shift F2 | vowel clips with a residual above 15 percent in F1 or F2 |
|---|---|---|---|---|---|---|---|---|
| Seed-VC | 26 | 606 | 626 | 1587 | 1303 | 1.12 | 0.91 | 19 of 26 |
| Seed-VC f0 44k | 26 | 606 | 627 | 1587 | 1281 | 1.10 | 0.85 | 21 of 26 |
| Chatterbox VC | 26 | 606 | 615 | 1587 | 1366 | 1.08 | 1.02 | 16 of 26 |

### Fricatives, one row per sound and origin: COG Hz / HF>3k share / voiced fraction, source then converted (Seed-VC | Seed-VC f0 | Chatterbox)

| sound | origin | source | Seed-VC | Seed-VC f0 44k | Chatterbox VC |
|---|---|---|---|---|---|
| cons-s | human | 8377 / 0.99 / 0.00 | 8716 / 0.98 / 0.00 | 3826 / 0.52 / 0.25 | 610 / 0.02 / 0.72 |
| cons-s | rc | 7745 / 0.97 / 0.00 | 8401 / 0.99 / 0.00 | 5548 / 0.95 / 0.00 | 1130 / 0.13 / 0.39 |
| digraph-sh | rc | 3764 / 0.45 / 0.00 | 4501 / 0.91 / 0.00 | 3894 / 0.70 / 0.00 | 2747 / 0.25 / 0.20 |
| cons-f | human | 4089 / 0.51 / 0.33 | 6276 / 0.78 / 0.30 | 1586 / 0.18 / 0.63 | 2571 / 0.37 / 0.39 |
| cons-f | rc | 5982 / 0.74 / 0.00 | 6625 / 0.81 / 0.00 | 3756 / 0.56 / 0.00 | 4246 / 0.65 / 0.00 |
| digraph-th-quiet | rc | 6415 / 0.80 / 0.00 | 8234 / 0.94 / 0.00 | 6364 / 0.94 / 0.00 | 4412 / 0.62 / 0.00 |
| cons-h | human | 1976 / 0.23 / 0.00 | 2591 / 0.28 / 0.00 | 2611 / 0.31 / 0.00 | 1266 / 0.11 / 0.19 |
| cons-h | rc | 2584 / 0.38 / 0.00 | 2416 / 0.27 / 0.00 | 2279 / 0.24 / 0.00 | 2229 / 0.27 / 0.00 |
| cons-v | human | 287 / 0.01 / 0.95 | 6369 / 0.71 / 0.26 | 2293 / 0.25 / 0.95 | 281 / 0.00 / 0.86 |
| cons-v | rc | 280 / 0.01 / 1.00 | 695 / 0.05 / 0.88 | 300 / 0.00 / 0.98 | 333 / 0.00 / 0.98 |
| cons-z | rc | 597 / 0.06 / 0.92 | 1071 / 0.11 / 0.87 | 437 / 0.01 / 0.98 | 303 / 0.00 / 0.96 |
| digraph-th-voiced | rc | 244 / 0.00 / 0.88 | 1740 / 0.18 / 0.87 | 384 / 0.00 / 0.98 | 292 / 0.00 / 0.88 |
| digraph-zh | rc | 1169 / 0.09 / 0.68 | 3175 / 0.51 / 0.64 | 1007 / 0.16 / 0.71 | 955 / 0.14 / 0.67 |

### Vowel identity by formants (F1, F2 after removing the model's median shift): is the nearest source vowel the converted clip's own sound?

| model | vowel clips | nearest source vowel is own sound | mean log distance to own source | mean log distance to nearest other-sound source |
|---|---|---|---|---|
| Seed-VC | 26 | 3 of 26 | 0.35 | 0.12 |
| Seed-VC f0 44k | 26 | 5 of 26 | 0.33 | 0.12 |
| Chatterbox VC | 26 | 6 of 26 | 0.24 | 0.10 |

### Per sound: mean drift over the 6 takes (human + course, 3 models), worst 15, and the best 5

| sound | mean drift | takes | loud-part dur ratio median | content ratio median | worst take |
|---|---|---|---|---|---|
| long-a | 1.36 | 3 | 0.96 | 0.17 | rc-a-long__cbvc |
| short-e | 1.34 | 6 | 0.96 | 0.72 | rc-e-short__seedf0 |
| short-i | 1.29 | 6 | 1.05 | 0.94 | human-short-i__seed |
| cons-s | 1.25 | 6 | 0.97 | 0.44 | human-cons-s__cbvc |
| cons-v | 1.21 | 6 | 0.96 | 0.69 | human-cons-v__seed |
| r-air | 1.16 | 3 | 0.99 | 0.80 | rc-air__seed |
| r-ure | 1.10 | 3 | 0.98 | 0.21 | rc-ure__seed |
| short-a | 1.01 | 6 | 1.00 | 0.38 | human-short-a__cbvc |
| digraph-th-voiced | 0.94 | 3 | 0.99 | 0.87 | rc-th_v__seed |
| long-i | 0.91 | 3 | 0.98 | 0.12 | rc-i-long__seedf0 |
| extra-qu | 0.87 | 6 | 1.34 | 0.48 | rc-qu__seed |
| schwa | 0.84 | 3 | 1.09 | 0.68 | rc-schwa__seedf0 |
| short-o | 0.83 | 6 | 1.04 | 0.31 | rc-o-short__seedf0 |
| long-o | 0.79 | 3 | 0.97 | 0.22 | rc-o-long__seedf0 |
| r-or | 0.78 | 3 | 0.95 | 0.36 | rc-or__cbvc |
| ... | | | | | |
| cons-w | 0.29 | 6 | 1.05 | 0.54 | rc-w__cbvc |
| stop-g | 0.24 | 6 | 1.13 | 0.17 | rc-g__seedf0 |
| cons-l | 0.23 | 6 | 0.99 | 0.21 | rc-l__seedf0 |
| cons-y | 0.18 | 6 | 1.00 | 0.40 | human-cons-y__seed |
| stop-j | 0.18 | 3 | 0.97 | 0.20 | rc-j__seedf0 |

### Listen to these first: the 30 takes with the largest drift score (all models)

| rank | take id (studio) | file | sound | drift | loud-part duration x | content ratio | biggest part | critic p(src) -> p(conv) |
|---|---|---|---|---|---|---|---|---|
| 1 | 351 | human-cons-v__seed | cons-v | 3.31 | 0.94 | 0.92 | cog 10.3 | 0.07 -> 0.03 |
| 2 | 353 | human-cons-s__cbvc | cons-s | 3.11 | 0.93 | 0.57 | cog 8.7 | 0.08 -> 0.01 |
| 3 | 363 | rc-a-long__cbvc | long-a | 2.32 | 0.90 | 0.80 | F2 7.0 | n/a |
| 4 | 363 | rc-s__cbvc | cons-s | 2.25 | 0.98 | 0.25 | cog 6.4 | 0.42 -> 0.04 |
| 5 | 351 | human-short-i__seed | short-i | 2.08 | 1.08 | 1.17 | F2 4.5 | 0.44 -> 0.00 |
| 6 | 352 | human-cons-v__seedf0 | cons-v | 1.85 | 0.95 | 0.74 | cog 6.9 | 0.07 -> 0.01 |
| 7 | 352 | human-short-i__seedf0 | short-i | 1.79 | 1.11 | 0.97 | F2 3.7 | 0.44 -> 0.02 |
| 8 | 361 | rc-th_v__seed | digraph-th-voiced | 1.75 | 1.03 | 0.84 | cog 6.5 | n/a |
| 9 | 361 | rc-air__seed | r-air | 1.72 | 0.99 | 0.80 | F2 3.8 | n/a |
| 10 | 352 | human-cons-f__seedf0 | cons-f | 1.60 | 0.72 | 1.19 | cog 3.2 | 0.00 -> 0.00 |
| 11 | 362 | rc-e-short__seedf0 | short-e | 1.53 | 0.95 | 0.88 | F2 2.9 | 0.00 -> 0.00 |
| 12 | 351 | human-short-u__seed | short-u | 1.49 | 1.02 | 0.13 | F1 2.9 | 0.01 -> 0.02 |
| 13 | 353 | human-short-a__cbvc | short-a | 1.47 | 0.94 | 0.54 | F2 3.4 | 0.93 -> 0.34 |
| 14 | 361 | rc-e-short__seed | short-e | 1.44 | 0.98 | 0.92 | F2 4.0 | 0.00 -> 0.00 |
| 15 | 362 | rc-o-short__seedf0 | short-o | 1.42 | 1.03 | 0.79 | F2 2.6 | 0.01 -> 0.95 |
| 16 | 352 | human-short-e__seedf0 | short-e | 1.42 | 0.96 | 0.34 | F2 3.0 | 0.22 -> 0.01 |
| 17 | 352 | human-short-a__seedf0 | short-a | 1.41 | 1.17 | 0.60 | F2 2.8 | 0.93 -> 0.52 |
| 18 | 353 | human-short-e__cbvc | short-e | 1.41 | 1.02 | 0.56 | F2 3.5 | 0.22 -> 0.16 |
| 19 | 351 | human-short-e__seed | short-e | 1.39 | 0.94 | 0.23 | F2 3.9 | 0.22 -> 0.01 |
| 20 | 362 | rc-i-long__seedf0 | long-i | 1.34 | 1.05 | 0.12 | F2 3.2 | n/a |
| 21 | 352 | human-cons-s__seedf0 | cons-s | 1.33 | 0.94 | 0.85 | cog 2.6 | 0.08 -> 0.00 |
| 22 | 363 | rc-a-short__cbvc | short-a | 1.33 | 1.01 | 0.34 | F1 3.2 | 0.02 -> 0.58 |
| 23 | 361 | rc-ure__seed | r-ure | 1.29 | 0.98 | 0.21 | F2 3.7 | n/a |
| 24 | 361 | rc-zh__seed | digraph-zh | 1.27 | 1.04 | 0.70 | cog 3.3 | n/a |
| 25 | 361 | rc-p__seed | stop-p | 1.25 | 1.12 | 1.06 | tail_voiced 2.5 | 0.00 -> 0.00 |
| 26 | 361 | rc-qu__seed | extra-qu | 1.24 | 1.17 | 1.26 | content 2.1 | 0.01 -> 0.00 |
| 27 | 362 | rc-ure__seedf0 | r-ure | 1.24 | 1.01 | 0.11 | F2 3.4 | n/a |
| 28 | 362 | rc-o-long__seedf0 | long-o | 1.21 | 0.98 | 0.66 | F2 2.4 | n/a |
| 29 | 363 | rc-t__cbvc | stop-t | 1.21 | 3.81 | 0.11 | duration 3.3 | 0.01 -> 0.00 |
| 30 | 361 | rc-e-long__seed | long-e | 1.18 | 0.99 | 0.44 | F2 3.2 | n/a |

### Phone strings heard by the phoneme recogniser (greedy), the 12 sounds for the listening page

| sound | origin | source | Seed-VC | Seed-VC f0 | Chatterbox VC |
|---|---|---|---|---|---|
| cons-s | human | - | t iː t | ɛ iː s | l s |
| cons-s | rc | - | - | - | - |
| cons-f | human | - | m a | t əɜ tɕh a5 n | f |
| cons-f | rc | - | - | - | - |
| cons-v | human | v i | s i5 l əɜ | e r | - |
| cons-v | rc | d ɯ d e | f ɛ m i | ɪ n k y y ʎ i r | l ə v e |
| cons-z | rc | i | e a d a s | b a d r | ɛ ɹ s |
| cons-h | human | ħ | - | - | aː |
| cons-h | rc | h | x | - | a |
| cons-l | human | i l | i l | l | i l |
| cons-l | rc | ʉ | - | t | ʉ |
| cons-r | human | ɹ a | a n d l a | ə n d ɹ a | ʒ a |
| cons-r | rc | i.5 | ʌ | - | - |
| cons-n | human | - | - | - | d |
| cons-n | rc | - | p ʌ | - | i |
| stop-j | rc | ts. əɜ | tɕh iɛ5 | ts. i5 | ts. iɛ5 |
| digraph-ch | rc | - | t | t | tɕh i.5 |
| digraph-th-quiet | rc | - | - | t | - |
| short-a | human | aː | aː | - | a |
| short-a | rc | aː | a | aː | a |

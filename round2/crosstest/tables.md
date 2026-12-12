## main (v4 classifier)
| row | clips | top-1 (95% int.) | top-3 | mean p(intended) | accept @10% | accept @5% | mean p(not clean) |
|---|---|---|---|---|---|---|---|
| real_T1 | 102 | 52% (42 to 61) | 75% | 0.41 | 55% | 41% | 0.08 |
| real_T1_noSS | 77 | 64% (52 to 73) | 90% | 0.52 | 69% | 53% | 0.01 |
| piper_r2b_int8 | 47 | 60% (45 to 72) | 77% | 0.48 | 57% | 53% | 0.01 |
| piper_r1_calm | 47 | 57% (43 to 70) | 81% | 0.45 | 60% | 45% | 0.01 |
| tiny_alice | 47 | 51% (37 to 65) | 70% | 0.37 | 57% | 38% | 0.02 |
| tiny_v01 | 47 | 40% (28 to 55) | 60% | 0.33 | 47% | 34% | 0.04 |
| tiny_v03 | 47 | 32% (20 to 46) | 51% | 0.25 | 32% | 26% | 0.05 |
| tiny_v08 | 47 | 38% (26 to 53) | 53% | 0.25 | 43% | 19% | 0.02 |
| tiny_alice_nat | 47 | 60% (45 to 72) | 70% | 0.40 | 62% | 40% | 0.02 |

## second listener (v5 arm D classifier and v5 verifier)
| row | D top-1 | D accept @10% | verifier mean p | verifier accept @10% | verifier accept @5% |
|---|---|---|---|---|---|
| real_T1 | 46% | 57% | 0.53 | 57% | 51% |
| real_T1_noSS | 58% | 73% | 0.68 | 74% | 66% |
| piper_r2b_int8 | 51% | 53% | 0.52 | 53% | 53% |
| piper_r1_calm | 47% | 57% | 0.55 | 60% | 55% |
| tiny_alice | 51% | 57% | 0.59 | 64% | 53% |
| tiny_v01 | 43% | 47% | 0.51 | 55% | 45% |
| tiny_v03 | 36% | 36% | 0.43 | 45% | 38% |
| tiny_v08 | 43% | 45% | 0.49 | 49% | 47% |
| tiny_alice_nat | 55% | 64% | 0.63 | 72% | 64% |

## per sound: mean p(intended), v4
| sound | real T1 (n) | real no SoundScript | Piper r2b | Piper r1 | tiny alice | tiny v01 | tiny v08 | tiny v03 |
|---|---|---|---|---|---|---|---|---|
| stop-p | 0.48 (2) | 0.94 | 0.07 | 0.01 | 0.01 | 0.23 | 0.10 | 0.02 |
| stop-b | 0.32 (3) | 0.47 | 0.01 | 0.04 | 0.02 | 0.89 | 0.40 | 0.01 |
| stop-t | 0.43 (2) | 0.86 | 0.01 | 0.00 | 0.71 | 0.14 | 0.32 | 0.02 |
| stop-d | 0.32 (3) | 0.48 | 0.51 | 0.01 | 0.01 | 0.01 | 0.00 | 0.01 |
| stop-ck | 0.42 (2) | 0.84 | 0.01 | 0.33 | 0.09 | 0.03 | 0.01 | 0.01 |
| stop-g | 0.31 (3) | 0.46 | 0.01 | 0.01 | 0.03 | 0.01 | 0.02 | 0.01 |
| stop-j | 0.40 (2) | 0.73 | 0.06 | 0.18 | 0.06 | 0.01 | 0.01 | 0.91 |
| digraph-ch | 0.95 (1) | 0.95 | 0.03 | 0.83 | 0.03 | 0.04 | 0.38 | 0.02 |
| cons-w | 0.30 (2) | 0.58 | 0.90 | 0.94 | 0.82 | 0.11 | 0.02 | 0.07 |
| cons-y | 0.09 (3) | 0.13 | 0.96 | 0.95 | 0.29 | 0.01 | 0.80 | 0.13 |
| extra-qu | 0.05 (2) | 0.10 | 0.66 | 0.08 | 0.50 | 0.72 | 0.02 | 0.04 |
| extra-x | 0.80 (2) | 0.76 | 0.91 | 0.82 | 0.87 | 0.77 | 0.87 | 0.57 |
| cons-f | 0.19 (3) | 0.28 | 0.13 | 0.45 | 0.55 | 0.35 | 0.14 | 0.49 |
| cons-s | 0.54 (3) | 0.64 | 0.81 | 0.83 | 0.68 | 0.72 | 0.60 | 0.77 |
| digraph-sh | 0.95 (2) | 0.95 | 0.98 | 0.98 | 0.94 | 0.84 | 0.93 | 0.91 |
| digraph-th-quiet | 0.07 (2) | 0.07 | 0.52 | 0.03 | 0.54 | 0.43 | 0.50 | 0.13 |
| cons-v | 0.55 (3) | 0.81 | 0.40 | 0.27 | 0.03 | 0.22 | 0.01 | 0.01 |
| cons-z | 0.67 (3) | 0.82 | 0.86 | 0.72 | 0.01 | 0.00 | 0.01 | 0.01 |
| digraph-th-voiced | 0.57 (2) | 0.57 | 0.07 | 0.03 | 0.18 | 0.00 | 0.04 | 0.20 |
| digraph-zh | 0.93 (1) | 0.93 | 0.89 | 0.79 | 0.02 | 0.02 | 0.05 | 0.00 |
| cons-h | 0.48 (2) | 0.95 | 0.87 | 0.95 | 0.87 | 0.88 | 0.06 | 0.08 |
| cons-m | 0.44 (3) | 0.62 | 0.16 | 0.60 | 0.38 | 0.83 | 0.46 | 0.20 |
| cons-n | 0.42 (3) | 0.61 | 0.03 | 0.12 | 0.19 | 0.05 | 0.11 | 0.19 |
| digraph-ng | 0.18 (2) | 0.18 | 0.16 | 0.26 | 0.37 | 0.08 | 0.35 | 0.33 |
| cons-l | 0.42 (3) | 0.63 | 0.01 | 0.03 | 0.03 | 0.01 | 0.00 | 0.04 |
| cons-r | 0.31 (3) | 0.46 | 0.49 | 0.38 | 0.04 | 0.04 | 0.01 | 0.02 |
| short-a | 0.49 (3) | 0.73 | 0.35 | 0.49 | 0.56 | 0.43 | 0.19 | 0.37 |
| short-e | 0.20 (3) | 0.30 | 0.66 | 0.09 | 0.42 | 0.08 | 0.29 | 0.01 |
| short-i | 0.40 (3) | 0.61 | 0.76 | 0.75 | 0.27 | 0.02 | 0.00 | 0.21 |
| short-o | 0.10 (3) | 0.12 | 0.04 | 0.04 | 0.82 | 0.69 | 0.02 | 0.77 |
| short-u | 0.04 (3) | 0.05 | 0.08 | 0.04 | 0.03 | 0.02 | 0.01 | 0.02 |
| short-oo | 0.47 (2) | 0.47 | 0.07 | 0.02 | 0.02 | 0.01 | 0.01 | 0.02 |
| long-a | 0.85 (1) | 0.85 | 0.94 | 0.95 | 0.89 | 0.85 | 0.65 | 0.81 |
| long-e | 0.73 (2) | 0.73 | 0.69 | 0.87 | 0.61 | 0.49 | 0.41 | 0.72 |
| long-i | 0.91 (1) | 0.91 | 0.92 | 0.90 | 0.26 | 0.84 | 0.78 | 0.74 |
| long-o | 0.67 (1) | 0.67 | 0.85 | 0.90 | 0.04 | 0.01 | 0.02 | 0.21 |
| long-oo | 0.38 (3) | 0.38 | 0.20 | 0.19 | 0.02 | 0.02 | 0.01 | 0.03 |
| aw-au | 0.18 (2) | 0.18 | 0.12 | 0.28 | 0.18 | 0.10 | 0.02 | 0.12 |
| oi-oy | 0.86 (1) | 0.86 | 0.87 | 0.89 | 0.76 | 0.79 | 0.47 | 0.81 |
| ow-ou | 0.78 (1) | 0.78 | 0.90 | 0.79 | 0.90 | 0.83 | 0.87 | 0.85 |
| r-ar | 0.59 (2) | 0.59 | 0.82 | 0.92 | 0.66 | 0.90 | 0.01 | 0.55 |
| r-or | 0.33 (2) | 0.33 | 0.71 | 0.26 | 0.84 | 0.78 | 0.29 | 0.03 |
| r-er | 0.06 (2) | 0.06 | 0.13 | 0.21 | 0.23 | 0.27 | 0.00 | 0.04 |
| r-ear | 0.92 (1) | 0.92 | 0.91 | 0.91 | 0.81 | 0.77 | 0.83 | 0.39 |
| r-air | 0.69 (1) | 0.69 | 0.87 | 0.12 | 0.24 | 0.25 | 0.38 | 0.03 |
| schwa | 0.03 (2) | 0.03 | 0.01 | 0.02 | 0.06 | 0.05 | 0.08 | 0.01 |
| r-ure | 0.44 (1) | 0.44 | 0.95 | 0.90 | 0.40 | 0.08 | 0.39 | 0.01 |

## 10 weakest sounds: piper_r2b_int8
| sound | p(intended) | heard instead (top-1) | p(heard) | p(not clean) |
|---|---|---|---|---|
| stop-g | 0.01 | r-air | 0.45 | 0.01 |
| stop-t | 0.01 | digraph-sh | 0.49 | 0.00 |
| schwa | 0.01 | short-u | 0.28 | 0.01 |
| stop-b | 0.01 | short-u | 0.49 | 0.00 |
| stop-ck | 0.01 | digraph-th-quiet | 0.33 | 0.01 |
| cons-l | 0.01 | digraph-zh | 0.32 | 0.02 |
| digraph-ch | 0.03 | digraph-sh | 0.92 | 0.00 |
| cons-n | 0.03 | cons-v | 0.73 | 0.01 |
| short-o | 0.04 | r-or | 0.39 | 0.00 |
| stop-j | 0.06 | digraph-ch | 0.36 | 0.09 |

## 10 weakest sounds: tiny_alice
| sound | p(intended) | heard instead (top-1) | p(heard) | p(not clean) |
|---|---|---|---|---|
| cons-z | 0.01 | cons-n | 0.45 | 0.05 |
| stop-d | 0.01 | r-er | 0.51 | 0.01 |
| stop-p | 0.01 | cons-h | 0.95 | 0.00 |
| stop-b | 0.02 | cons-v | 0.22 | 0.00 |
| long-oo | 0.02 | cons-n | 0.72 | 0.00 |
| digraph-zh | 0.02 | cons-n | 0.23 | 0.00 |
| short-oo | 0.02 | r-or | 0.31 | 0.00 |
| digraph-ch | 0.03 | stop-ck | 0.29 | 0.08 |
| stop-g | 0.03 | r-ear | 0.28 | 0.04 |
| cons-l | 0.03 | long-oo | 0.18 | 0.02 |

## 10 weakest sounds: piper_r1_calm
| sound | p(intended) | heard instead (top-1) | p(heard) | p(not clean) |
|---|---|---|---|---|
| stop-t | 0.00 | digraph-sh | 0.54 | 0.00 |
| stop-p | 0.01 | r-ear | 0.49 | 0.00 |
| stop-d | 0.01 | r-ear | 0.72 | 0.00 |
| stop-g | 0.01 | r-ear | 0.46 | 0.00 |
| short-oo | 0.02 | r-or | 0.63 | 0.00 |
| schwa | 0.02 | r-er | 0.30 | 0.01 |
| digraph-th-quiet | 0.03 | extra-x | 0.81 | 0.01 |
| digraph-th-voiced | 0.03 | cons-v | 0.58 | 0.01 |
| cons-l | 0.03 | cons-r | 0.27 | 0.00 |
| short-u | 0.04 | r-er | 0.48 | 0.00 |

both-in-weakest-10: ['cons-l', 'digraph-ch', 'stop-b', 'stop-g']
both-in-weakest-15: ['cons-l', 'digraph-ch', 'schwa', 'short-oo', 'short-u', 'stop-b', 'stop-g', 'stop-p']
top-1 wrong for both (n=14): ['stop-p', 'stop-b', 'stop-ck', 'stop-g', 'stop-j', 'digraph-ch', 'digraph-th-voiced', 'cons-n', 'cons-l', 'short-u', 'short-oo', 'aw-au', 'r-er', 'schwa']
paired top-1 diff r2b - tiny_alice: 0.085, bootstrap 95% -0.064 to 0.234; both right 19, only r2b 9, only tiny 5, neither 14
mean p diff r2b - tiny_alice: 0.108, 95% 0.006 to 0.208

T1 by source:
wh_g002 25 16% 32% 0.08 12%
wh_j001 30 50% 80% 0.39 60%
wh_r001 47 72% 96% 0.60 74%
piper_r2b_int8 clips with p(not clean) > 0.5: 0
piper_r1_calm clips with p(not clean) > 0.5: 0
tiny_alice clips with p(not clean) > 0.5: 0
tiny_v01 clips with p(not clean) > 0.5: 0
tiny_v03 clips with p(not clean) > 0.5: 0
tiny_v08 clips with p(not clean) > 0.5: 0
tiny_alice_nat clips with p(not clean) > 0.5: 0

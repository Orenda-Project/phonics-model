# APPROVED set status (Tue Dec 15 08:09:45 PM PKT 2026)

selfcheck: OK 4406 cuts, 60 speakers, 42 sounds

# Approved set report (machine-made; batch 1 reviewed by ear, the rest not)
Rules from Kamal's review: cons-w excluded; two wrong cuts dropped (finds / york); ear-confirmed sounds keep all cuts passing machine checks; hard classes ['digraph-th-quiet', 'r-air', 'r-ar', 'r-ear', 'r-er', 'r-or', 'schwa', 'short-i', 'short-o', 'short-u'] keep only cuts where the v6 top-1 equals the label; r-vowels, aw-au and short-o only from English and British accent speakers (Scottish, Irish, American, Canadian, Indian, Welsh, South African, Australian, New Zealand dropped for these). Caps: 150 per sound, 4 per speaker per sound.
Length fix: the cut is now the FULL aligned phone span (+5 ms each side) when it passes the machine checks, else the old 70 percent core plus context. Ranking is longest first (duration, then stress, then pause position, then aligner confidence). Stops and affricates stay burst-only. No time stretching.
Kept 4406 cuts from 2893 utterances, 60 speakers. Span kinds: {'full': 3483, 'core': 250, 'burst': 673}. Gate rejects: {'v6_top1_differs': 1254, 'gated_unscored': 614}.
Unmarked-by-ear classes (s sh v h n l r, vowels except the gated ones) were not v6 scored (v6_ver null in the manifest).

| sound | basis | passed checks (all) | eligible | kept | speakers | median s before (batch 1) | median s after | share >= 0.16 s |
|---|---|---|---|---|---|---|---|---|
| aw-au | ear_confirmed_class | 259 | 58 | 40 | 11 | 0.124 | 0.140 | 0.07 |
| cons-f | ear_confirmed_class | 718 | 717 | 150 | 54 | 0.103 | 0.130 | 0.32 |
| cons-h | unmarked_class | 174 | 174 | 131 | 51 | 0.110 | 0.110 | 0.09 |
| cons-l | unmarked_class | 1937 | 1937 | 150 | 52 | 0.106 | 0.170 | 0.66 |
| cons-m | ear_confirmed_class | 1836 | 1836 | 150 | 53 | 0.117 | 0.180 | 0.89 |
| cons-n | unmarked_class | 4698 | 4698 | 150 | 52 | 0.131 | 0.190 | 1.00 |
| cons-r | unmarked_class | 968 | 968 | 150 | 48 | 0.096 | 0.120 | 0.05 |
| cons-s | unmarked_class | 3720 | 3720 | 150 | 48 | 0.131 | 0.190 | 0.91 |
| cons-v | unmarked_class | 919 | 919 | 150 | 55 | 0.103 | 0.150 | 0.34 |
| cons-w | excluded by ear (3 of 3 wrong) | 728 | 0 | 0 | 0 | 0.103 | - | - |
| cons-y | ear_confirmed_class | 143 | 142 | 130 | 60 | 0.103 | 0.110 | 0.09 |
| cons-z | ear_confirmed_class | 1649 | 1649 | 150 | 53 | 0.117 | 0.210 | 0.96 |
| digraph-ch | ear_confirmed_class | 71 | 71 | 71 | 39 | 0.158 | 0.172 | 0.66 |
| digraph-ng | ear_confirmed_class | 691 | 691 | 150 | 53 | 0.110 | 0.155 | 0.50 |
| digraph-sh | unmarked_class | 960 | 960 | 150 | 51 | 0.110 | 0.130 | 0.18 |
| digraph-th-quiet | v6_top1_agree | 247 | 247 | 28 | 23 | 0.103 | 0.115 | 0.21 |
| digraph-th-voiced | ear_confirmed_class | 479 | 479 | 150 | 53 | 0.103 | 0.120 | 0.17 |
| digraph-zh | ear_confirmed_class | 82 | 82 | 81 | 39 | 0.103 | 0.100 | 0.01 |
| extra-qu | none | 0 | 0 | 0 | 0 | 0.000 | - | - |
| extra-x | none | 0 | 0 | 0 | 0 | 0.000 | - | - |
| long-a | unmarked_class | 1027 | 1027 | 150 | 50 | 0.124 | 0.170 | 0.66 |
| long-e | unmarked_class | 616 | 616 | 150 | 55 | 0.124 | 0.160 | 0.59 |
| long-i | unmarked_class | 1099 | 1099 | 150 | 52 | 0.124 | 0.170 | 0.69 |
| long-o | unmarked_class | 975 | 975 | 150 | 53 | 0.124 | 0.190 | 0.91 |
| long-oo | unmarked_class | 411 | 411 | 150 | 54 | 0.117 | 0.140 | 0.29 |
| oi-oy | unmarked_class | 151 | 151 | 141 | 55 | 0.124 | 0.140 | 0.28 |
| ow-ou | unmarked_class | 294 | 294 | 150 | 53 | 0.124 | 0.140 | 0.22 |
| r-air | v6_top1_agree | 194 | 46 | 3 | 3 | 0.131 | 0.120 | 0.00 |
| r-ar | none | 499 | 115 | 0 | 0 | 0.124 | - | - |
| r-ear | v6_top1_agree | 182 | 38 | 7 | 4 | 0.159 | 0.239 | 1.00 |
| r-er | v6_top1_agree | 381 | 106 | 7 | 5 | 0.124 | 0.170 | 0.71 |
| r-or | v6_top1_agree | 586 | 138 | 1 | 1 | 0.124 | 0.200 | 1.00 |
| r-ure | none | 0 | 0 | 0 | 0 | 0.000 | - | - |
| schwa | v6_top1_agree | 573 | 573 | 2 | 2 | 0.124 | 0.120 | 0.00 |
| short-a | unmarked_class | 526 | 526 | 150 | 52 | 0.117 | 0.150 | 0.35 |
| short-e | unmarked_class | 463 | 463 | 150 | 51 | 0.117 | 0.140 | 0.24 |
| short-i | v6_top1_agree | 734 | 734 | 150 | 52 | 0.124 | 0.140 | 0.29 |
| short-o | v6_top1_agree | 405 | 59 | 1 | 1 | 0.124 | 0.110 | 0.00 |
| short-oo | unmarked_class | 47 | 47 | 47 | 32 | 0.131 | 0.130 | 0.09 |
| short-u | v6_top1_agree | 196 | 196 | 114 | 48 | 0.117 | 0.120 | 0.05 |
| stop-b | ear_confirmed_class | 29 | 29 | 29 | 19 | 0.050 | 0.044 | 0.00 |
| stop-ck | ear_confirmed_class | 148 | 148 | 104 | 40 | 0.084 | 0.090 | 0.00 |
| stop-d | ear_confirmed_class | 312 | 312 | 150 | 53 | 0.089 | 0.102 | 0.00 |
| stop-g | ear_confirmed_class | 28 | 28 | 28 | 19 | 0.053 | 0.054 | 0.00 |
| stop-j | ear_confirmed_class | 57 | 57 | 57 | 37 | 0.137 | 0.146 | 0.44 |
| stop-p | ear_confirmed_class | 110 | 110 | 84 | 38 | 0.066 | 0.062 | 0.00 |
| stop-t | ear_confirmed_class | 434 | 434 | 150 | 50 | 0.075 | 0.102 | 0.00 |

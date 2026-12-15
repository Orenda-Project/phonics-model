# vctk_cuts report (machine-made, NOT heard by a human)

Aligner: wav2vec2 phoneme-CTC model facebook/wav2vec2-lv-60-espeak-cv-ft (CPU), forced alignment of espeak-ng en-gb-x-rp phones of the VCTK text with my own numpy CTC Viterbi. Boundaries are midpoints between CTC spikes, clipped by an energy pause mask, so they are about +-20-40 ms accurate. Cuts keep the middle 70 percent of the phone span plus 20 ms context each side, 12 ms fades, no time stretch.
Source audio: speaker_r10/data/mix/wavs (22.05 kHz, read only). Output: 22050 Hz mono PCM_16, loudness -18 LUFS (clips under 0.6 s measured tiled), peak capped at 0.9.
Kept 3665 cuts from 1140 utterances, 60 speakers. Caps: at most 150 per sound, 4 per speaker per sound. v6 verifier score kept in the manifest; clips with v6_ver below 0.02 were dropped (17); 1934 passing candidates were unscored.

## Per class
| class | candidates | passed checks | kept | v6 top1 = sound | v6 ok (10% thr) |
|---|---|---|---|---|---|
| sonorant | 2775 | 2154 | 863 | 695/863 | 729/863 |
| stop | 464 | 248 | 232 | 145/232 | 135/232 |
| unvoiced_fricative | 1898 | 1141 | 494 | 405/494 | 391/494 |
| voiced_fricative | 1333 | 615 | 419 | 347/419 | 342/419 |
| vowel | 2803 | 1890 | 1657 | 721/1657 | 804/1657 |

## Per sound
| sound | class | candidates | passed checks | kept | speakers | v6 top1 = sound | v6 ok (10%) | median dur s |
|---|---|---|---|---|---|---|---|---|
| aw-au | vowel | 75 | 53 | 53 | 34 | 22/53 | 10/53 | 0.124 |
| cons-f | unvoiced_fricative | 340 | 135 | 124 | 49 | 96/124 | 90/124 | 0.103 |
| cons-h | unvoiced_fricative | 207 | 27 | 27 | 20 | 18/27 | 19/27 | 0.110 |
| cons-l | sonorant | 501 | 387 | 150 | 53 | 105/150 | 148/150 | 0.106 |
| cons-m | sonorant | 433 | 359 | 150 | 55 | 147/150 | 148/150 | 0.117 |
| cons-n | sonorant | 1159 | 944 | 150 | 53 | 115/150 | 88/150 | 0.131 |
| cons-r | sonorant | 239 | 183 | 150 | 56 | 111/150 | 128/150 | 0.096 |
| cons-s | unvoiced_fricative | 1023 | 728 | 150 | 54 | 140/150 | 109/150 | 0.131 |
| cons-v | voiced_fricative | 259 | 183 | 150 | 55 | 115/150 | 125/150 | 0.103 |
| cons-w | sonorant | 255 | 125 | 115 | 53 | 108/115 | 100/115 | 0.103 |
| cons-y | sonorant | 43 | 30 | 30 | 22 | 24/30 | 28/30 | 0.103 |
| cons-z | voiced_fricative | 738 | 309 | 150 | 51 | 145/150 | 149/150 | 0.117 |
| digraph-ch | stop | 15 | 13 | 13 | 12 | 12/13 | 12/13 | 0.158 |
| digraph-ng | sonorant | 145 | 126 | 118 | 50 | 85/118 | 89/118 | 0.110 |
| digraph-sh | unvoiced_fricative | 225 | 208 | 150 | 54 | 149/150 | 149/150 | 0.110 |
| digraph-th-quiet | unvoiced_fricative | 103 | 43 | 43 | 31 | 2/43 | 24/43 | 0.103 |
| digraph-th-voiced | voiced_fricative | 318 | 107 | 103 | 48 | 73/103 | 53/103 | 0.103 |
| digraph-zh | voiced_fricative | 18 | 16 | 16 | 14 | 14/16 | 15/16 | 0.103 |
| extra-qu | sonorant | 0 | 0 | 0 | 0 | 0/0 | 0/0 | 0.000 |
| extra-x | sonorant | 0 | 0 | 0 | 0 | 0/0 | 0/0 | 0.000 |
| long-a | vowel | 233 | 193 | 150 | 49 | 108/150 | 110/150 | 0.124 |
| long-e | vowel | 143 | 117 | 110 | 40 | 83/110 | 82/110 | 0.124 |
| long-i | vowel | 315 | 205 | 150 | 56 | 71/150 | 113/150 | 0.124 |
| long-o | vowel | 268 | 223 | 150 | 52 | 101/150 | 94/150 | 0.124 |
| long-oo | vowel | 90 | 72 | 71 | 36 | 40/71 | 21/71 | 0.117 |
| oi-oy | vowel | 32 | 29 | 29 | 24 | 17/29 | 22/29 | 0.124 |
| ow-ou | vowel | 78 | 65 | 62 | 37 | 24/62 | 37/62 | 0.124 |
| r-air | vowel | 45 | 38 | 36 | 30 | 10/36 | 22/36 | 0.131 |
| r-ar | vowel | 145 | 113 | 106 | 51 | 18/106 | 54/106 | 0.124 |
| r-ear | vowel | 33 | 30 | 29 | 26 | 12/29 | 13/29 | 0.159 |
| r-er | vowel | 83 | 71 | 69 | 38 | 30/69 | 35/69 | 0.124 |
| r-or | vowel | 142 | 122 | 111 | 53 | 10/111 | 4/111 | 0.124 |
| r-ure | vowel | 0 | 0 | 0 | 0 | 0/0 | 0/0 | 0.000 |
| schwa | vowel | 200 | 112 | 106 | 49 | 1/106 | 70/106 | 0.124 |
| short-a | vowel | 220 | 105 | 100 | 49 | 38/100 | 26/100 | 0.117 |
| short-e | vowel | 141 | 89 | 86 | 45 | 50/86 | 54/86 | 0.117 |
| short-i | vowel | 348 | 131 | 119 | 50 | 46/119 | 21/119 | 0.124 |
| short-o | vowel | 138 | 85 | 83 | 45 | 18/83 | 9/83 | 0.124 |
| short-oo | vowel | 9 | 7 | 7 | 7 | 4/7 | 4/7 | 0.131 |
| short-u | vowel | 65 | 30 | 30 | 24 | 18/30 | 3/30 | 0.117 |
| stop-b | stop | 13 | 7 | 7 | 6 | 7/7 | 5/7 | 0.050 |
| stop-ck | stop | 57 | 32 | 32 | 19 | 22/32 | 27/32 | 0.084 |
| stop-d | stop | 142 | 67 | 64 | 35 | 16/64 | 6/64 | 0.089 |
| stop-g | stop | 10 | 9 | 9 | 7 | 7/9 | 7/9 | 0.053 |
| stop-j | stop | 10 | 9 | 8 | 6 | 2/8 | 2/8 | 0.137 |
| stop-p | stop | 35 | 24 | 23 | 16 | 21/23 | 16/23 | 0.066 |
| stop-t | stop | 182 | 87 | 76 | 38 | 58/76 | 60/76 | 0.075 |

## Rejects per check (candidate counts; one candidate can fail several)
{"voicing_ok": 2522, "energy_ok": 766, "no_pause_inside": 122, "centroid_ok": 174}
Rejected before becoming candidates: {"too_short_vowel": 11292, "stop_not_at_pause": 6518, "span_too_short": 1771, "too_short_sonorant": 4269, "too_short_voiced_fricative": 1636, "too_short_unvoiced_fricative": 1359, "stop_no_burst": 214, "skip_or_spelling": 19, "stop_too_short": 195}
Dropped by caps (ranked below the cap): 432.

## Mapping table (espeak en-gb-x-rp unit -> sound id)
- æ -> short-a (continuant/vowel)
- ɛ -> short-e (continuant/vowel)
- ɪ -> short-i (continuant/vowel)
- ɒ -> short-o (continuant/vowel)
- ʌ -> short-u (continuant/vowel)
- ʊ -> short-oo (continuant/vowel)
- eɪ -> long-a (continuant/vowel)
- iː -> long-e (continuant/vowel)
- aɪ -> long-i (continuant/vowel)
- əʊ -> long-o (continuant/vowel)
- uː -> long-oo (continuant/vowel)
- ɔː -> @or_aw (continuant/vowel)
- ɔɪ -> oi-oy (continuant/vowel)
- aʊ -> ow-ou (continuant/vowel)
- ɑː -> r-ar (continuant/vowel)
- ɜː -> r-er (continuant/vowel)
- ɪə -> r-ear (continuant/vowel)
- eə -> r-air (continuant/vowel)
- ʊə -> r-ure (continuant/vowel)
- iə -> r-ear (continuant/vowel)
- ə -> schwa (continuant/vowel)
- ɐ -> schwa (continuant/vowel)
- p -> stop-p (stop/affricate)
- b -> stop-b (stop/affricate)
- t -> stop-t (stop/affricate)
- d -> stop-d (stop/affricate)
- k -> stop-ck (stop/affricate)
- ɡ -> stop-g (stop/affricate)
- dʒ -> stop-j (stop/affricate)
- tʃ -> digraph-ch (stop/affricate)
- w -> cons-w (continuant/vowel)
- j -> cons-y (continuant/vowel)
- f -> cons-f (continuant/vowel)
- s -> cons-s (continuant/vowel)
- ʃ -> digraph-sh (continuant/vowel)
- θ -> digraph-th-quiet (continuant/vowel)
- v -> cons-v (continuant/vowel)
- z -> cons-z (continuant/vowel)
- ð -> digraph-th-voiced (continuant/vowel)
- ʒ -> digraph-zh (continuant/vowel)
- h -> cons-h (continuant/vowel)
- m -> cons-m (continuant/vowel)
- n -> cons-n (continuant/vowel)
- ŋ -> digraph-ng (continuant/vowel)
- l -> cons-l (continuant/vowel)
- ɹ -> cons-r (continuant/vowel)
- ɔː is split by spelling: words with aw, au, ough, all, alk, alt, alc, ald, alw, alm or starting al -> aw-au; else words with or, oar, oor, our, ore, ar -> r-or; other spellings skipped.
- ɑː -> r-ar for any spelling (same sound). ɐ and ə both -> schwa. British non-rhotic: r-vowels are the vowel itself (ɑː ɔː ɜː ɪə eə ʊə), the following linking r (ɹ) is a separate cons-r unit.
- Stops and affricates (label stop_cut_final / stop_cut_initial): only word-final before a pause with a detected burst, or word-initial after a pause, burst + aspiration only, 40 ms minimum.
- Skipped: qu, x, ng-k (composites), ɛː, other espeak units, any unit whose cut is under 90 ms (110 ms for vowels).
- Accent note: VCTK is mixed accents (American, Scottish, Irish, Indian, South African ...). Labels come from a British RP dictionary form, so for rhotic or non-RP speakers the vowel realised can differ from the label; the aligner confidence and v6 score are the only guards.

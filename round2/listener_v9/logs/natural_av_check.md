# Natural added-vowel check (2026-12-19)

Question: is teacher_tf5's drop in added-vowel (AV) wrong-accept a real skill, or did it learn the splice recipe that also built T2's AV clips?
Set: REAL clips only (T2 'pos' consonant clips of held-out speakers; no spliced or constructed clip). Labels from the wav2vec2-espeak phone recogniser (phonrec10), run on the real waves by chk_phonrec.py.

## Set sizes

| group | clips | speakers |
|---|---|---|
| NAT_VOWEL | 140 | 11 |
| NAT_CLEAN | 30 | 3 |
| NAT_CLEAN_chk_only | 1 | 1 |
| NAT_CLEAN_strict | 16 | 3 |

Recogniser label counts (Chaski 'chk' = 147 correct consonant clips; T1c clean = 42 consonant clips): chk/NAT_CLEAN: 1, chk/NAT_VOWEL: 140, chk/NOTARGET_VOWEL: 6, t1c/NAT_CLEAN: 15, t1c/NAT_VOWEL: 6, t1c/NOTARGET_NOVOWEL: 14, t1c/NOTARGET_VOWEL: 7
Rules: NAT_VOWEL = recogniser hears the target phone (voicing/near-phone variants allowed, see TG in the script) and a vowel phone after it (Chaski only). NAT_CLEAN = Chaski clips with the target and no vowel after it, plus T1c clean clips with no vowel heard at all (target may be missed, isolated fricatives often are; NAT_CLEAN_strict requires the target heard). Clips where the target was not heard but a vowel was are excluded from both.

## Accept % by model, thresholds S25 (shipped per-sound, k=25) calibrated at x=0.10 on the p7 pool

| model | NAT_VOWEL accept (lower=better) | NAT_CLEAN accept (higher=better) | NAT_CLEAN chk-only | NAT_CLEAN strict | T2 AV WA | T2 SCHWA WA | T2 accept |
|---|---|---|---|---|---|---|---|
| teacher_v6 | 72.9 [64.4-79.5] | 70.0 [0.0-82.4] (clip Wilson 52-83) | 0.0 [0.0-0.0] (clip Wilson 0-79) | 87.5 [0.0-100.0] (clip Wilson 64-97) | 27.2 | 31.9 | 84.2 |
| teacher_tf5 | 31.4 [21.4-40.7] | 76.7 [0.0-94.1] (clip Wilson 59-88) | 0.0 [0.0-0.0] (clip Wilson 0-79) | 93.8 [0.0-100.0] (clip Wilson 72-99) | 11.0 | 11.4 | 77.9 |
| X1 | 58.6 [47.1-67.9] | 63.3 [33.3-100.0] (clip Wilson 46-78) | 100.0 [100.0-100.0] (clip Wilson 21-100) | 87.5 [66.7-100.0] (clip Wilson 64-97) | 28.8 | 32.2 | 80.4 |

- teacher_tf5 minus teacher_v6: NAT_VOWEL -41.4 pts [-47.3 to -33.6]; NAT_CLEAN +6.7 pts [+0.0 to +11.8]. T2-AV wrong-accept change -16.2 pts (relative -60%); NAT_VOWEL accept change -41.4 pts (relative -57%).
- X1 minus teacher_v6: NAT_VOWEL -14.3 pts [-27.5 to -0.9]; NAT_CLEAN -6.7 pts [-25.0 to +100.0]. T2-AV wrong-accept change +1.6 pts (relative +6%); NAT_VOWEL accept change -14.3 pts (relative -20%).

## Accept % by model, thresholds G (one global) calibrated at x=0.10 on the p7 pool

| model | NAT_VOWEL accept (lower=better) | NAT_CLEAN accept (higher=better) | NAT_CLEAN chk-only | NAT_CLEAN strict | T2 AV WA | T2 SCHWA WA | T2 accept |
|---|---|---|---|---|---|---|---|
| teacher_v6 | 76.4 [68.5-86.3] | 70.0 [0.0-88.2] (clip Wilson 52-83) | 0.0 [0.0-0.0] (clip Wilson 0-79) | 93.8 [0.0-100.0] (clip Wilson 72-99) | 28.8 | 34.4 | 82.4 |
| teacher_tf5 | 8.6 [2.3-13.2] | 73.3 [0.0-88.2] (clip Wilson 56-86) | 0.0 [0.0-0.0] (clip Wilson 0-79) | 93.8 [0.0-100.0] (clip Wilson 72-99) | 2.3 | 1.5 | 74.1 |
| X1 | 65.0 [54.3-73.9] | 56.7 [33.3-100.0] (clip Wilson 39-73) | 100.0 [100.0-100.0] (clip Wilson 21-100) | 75.0 [66.7-100.0] (clip Wilson 51-90) | 32.7 | 36.6 | 79.0 |

- teacher_tf5 minus teacher_v6: NAT_VOWEL -67.9 pts [-80.1 to -58.9]; NAT_CLEAN +3.3 pts [+0.0 to +8.3]. T2-AV wrong-accept change -26.5 pts (relative -92%); NAT_VOWEL accept change -67.9 pts (relative -89%).
- X1 minus teacher_v6: NAT_VOWEL -11.4 pts [-29.1 to +1.4]; NAT_CLEAN -13.3 pts [-17.6 to +100.0]. T2-AV wrong-accept change +3.9 pts (relative +13%); NAT_VOWEL accept change -11.4 pts (relative -15%).

## Verdict inputs

- S25: T2-AV relative reduction v6->tf5 60%; NAT_VOWEL relative reduction 57% (72.9 -> 31.4); NAT_CLEAN accept 70.0 -> 76.7.
- G: T2-AV relative reduction v6->tf5 92%; NAT_VOWEL relative reduction 89% (76.4 -> 8.6); NAT_CLEAN accept 70.0 -> 73.3.

Caveats: (1) NAT_CLEAN is thin: the 147 Chaski clips are 95% vowel-final, so only 1 Chaski clip is recogniser-clean; the clean control is T1c clean (3 speakers, 30 clips), so speaker-bootstrap CIs for NAT_CLEAN are very wide (use the clip Wilson interval). (2) Labels come from one phone recogniser; Chaski clips are repeated-syllable recordings ('b a a b a'), the recogniser can hallucinate vowels. (3) Thresholds are calibrated on the p7 negatives (which include AV); T2 is not used for the S25/G thresholds. (4) td5a/b/c: scored only if t2_watch has produced t2 and p7 preds; none existed at run time.

## Verdict

REAL GAIN (with a thin clean control). On 140 natural vowel-final Chaski clips (11 speakers, never spliced) teacher_tf5 accepts 31.4% vs v6 72.9% under shipped S25 thresholds (-41 pts, CI -47 to -34; relative -57% vs T2-AV relative -60%), and 8.6% vs 76.4% under one global threshold (relative -89% vs T2-AV -92%). Both are far above half of the T2-AV gain, so the gain is not just recipe-matching. NAT_CLEAN acceptance does not drop (70 to 77% S25, 70 to 73% G; clip Wilson 52-88), but that set is only 30 clips from 3 speakers (T1c), so "keeps clean acceptance" is weakly supported. X1 improves little (59-65% accept of natural vowels). td5a/b/c not scored: no preds yet.

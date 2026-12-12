# Crosstest: two speakers, one listener

Tier = research, internal only. **Nobody has listened to any of this clip audio.** All numbers come from a machine listener that is itself weak. Measure only; nothing was retrained.
Spark folder: `~/kamal/phonics-model/round2/crosstest/` (audio stays there). Text results and scripts are copied here.

## Short answer
- **No measurable difference between Piper r2b and tiny r3 (Alice voice).** Top-1: Piper r2b 60%, tiny 51% (47 clips each, 95% intervals about 45 to 72 and 37 to 65). Paired on the same 47 sounds the gap is 8.5 points, interval -6 to +23. By the 10-point noise rule, that is noise. Piper has a small edge on mean p(intended): 0.48 against 0.37 (difference 0.11, interval 0.01 to 0.21).
- Piper round 1 with calm settings (57%) is level with r2b (60%). Retraining in round 2 gave no gain on this listener.
- The tiny model is only as good as its Alice voice. The other tiny voices score 32 to 40% top-1 (v01, v03, v08). That is 20 points or more under Piper r2b, which is beyond the noise.
- Both speakers sit at the level of the real reference clips (52% on all of T1, 64% without SoundScript). A weak listener cannot tell "as good as real" from "as bad as real": see limits.
- Both fail the same family: stops (p, b, t, ck, g, j), ch, l, schwa, short-u. See section 4.

## 1. What was scored
| row | what | source of the wavs |
|---|---|---|
| real_T1 | 102 real isolated clips of 3 unseen website speakers (the listener never trained on them) | `round2/data/clips/real/...` |
| real_T1_noSS | the same without SoundScript (25 clips whose labels look like letter names) | same |
| piper_r2b_int8 | Piper r2b, int8 (19.5 MB), recipe settings `settings_r2b_int8.json` (noise 0 except unvoiced fricatives 0.667 / 0.3, a length scale per sound), seed 0 | **reused** `speaker_piper/out/r2b4000int8/seed0/`. Check: 6 sounds re-synthesised with `quant/r2b4000_int8c.onnx` match the reused wavs (max sample difference 3e-5, the 16-bit rounding step; `reuse_check.json`). |
| piper_r1_calm | Piper round 1 medium (fp32, step 5500) with the calm per-class settings found by measurement, seed 0 | **reused** `speaker_piper/out/r1base/seed0/`. I did not re-synthesise it; the folder name and its `settings_final.json` (noise 0, fricatives 0.45) are my only evidence of which checkpoint it is. |
| tiny_alice, tiny_v01, tiny_v03, tiny_v08 | tiny speaker r3, `export/final3/tiny_speaker_fp16.onnx` (the delivered file), method `seedvc`, **new** synthesis. Length of each sound = the length of the Piper r2b clip of the same sound, so both speakers get the same duration. | `audio/tiny_<voice>/` |
| tiny_alice_nat | tiny Alice at its own natural lengths (mean real training clip, so stops are short) | **reused** `speaker_tiny/out/r3a/len1.0__*.wav` (sensitivity row only) |
Every speaker row has exactly one clip per sound (47). All 47 sounds, in `inventory/en.tsv` order. Same scoring script (`scripts/score_all.py`), same preprocessing (peak 0.9, trim at -40 dB, 16 kHz) and the same thresholds for every row.

Listeners. Main: **v4 round-3 xlsr classifier** through `scorer.py` (`export/listener_v4.pt`). Honest thresholds stored in that file: accept if p(intended) > 0.222 (10% target) or > 0.483 (5% target). Second: the **v5 arm D classifier** and the **v5 verifier** (`v5/ver_D.pt`, its own thresholds 0.155 / 0.360 from `v5/ver_D.json`). The verifier has no importable entry point (`verifier.py` trains when imported), so `score_all.py` has a copy of its model class and loads the saved weights.
Reproduction check against the earlier reports: arm D top-1 on T1 46% (report: 46%), verifier accept-correct at 10% on T1 57% (report: 57%), arm D without SoundScript 74% (report: 74%). v4 on T1: I get 52% top-1 / 75% top-3, the report says 51% / 75% (one clip differs; SoundScript 4 of 25 here, 3 of 25 in the report; fp16 weights). Good enough.

## 2. Row table (main listener: v4 classifier)
Accept @10% means p(intended) above 0.222.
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

Reading it: intervals on 47 clips are about +-14 points; on the reference, about +-10. The three best speaker rows (Piper r2b, Piper r1, tiny Alice) are not separable from each other or from the real rows. The tiny voices v01, v03, v08 are lower. Tiny Alice at natural (shorter) lengths scores 60% top-1 against 51% at Piper's lengths: a 9-point move from length alone, again inside the noise, but a reason not to compare speakers at unequal lengths.
Mean p(not a clean sound) is 0.01 to 0.05 for every speaker clip. The listener **never flags a speaker clip as noisy or broken** (0 clips above 0.5). It is not a quality meter.
T1 by source (top-1 / top-3): SoundScript 16% / 32%, jbdowse 50% / 80%, Read Naturally 72% / 96%. SoundScript drags the all-T1 row down.

### Second listener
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
Same picture: arm D top-1 is 51% for Piper r2b and 51% for tiny Alice. The verifier accepts 53% of Piper r2b and 64% of tiny Alice at its 10% threshold (real T1: 57%; without SoundScript 74%). A 11-point gap in the other direction, so there is no stable ranking between the two.

## 3. Per sound: mean p(intended), v4 classifier
One clip per speaker per sound. The real column is the mean over the 1 to 3 T1 clips of that sound (n in brackets). Most single cells are near 0 or near 1, so read them as "heard right / heard wrong", not as a fine scale.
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

## 4. The 10 weakest sounds per speaker (what the listener heard instead; top-1 of the one clip)
**Piper r2b**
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

**Tiny r3 (Alice)**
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

**Piper round 1 (calm)**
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

Sounds in both weakest-10 lists (r2b and tiny): cons-l, digraph-ch, stop-b, stop-g. Sounds where **both speakers' top-1 is wrong** (14): stop-p, stop-b, stop-ck, stop-g, stop-j, digraph-ch, digraph-th-voiced, cons-n, cons-l, short-u, short-oo, aw-au, r-er, schwa. The ten with the lowest combined p(intended): stop-b, stop-g, cons-l, digraph-ch, schwa, stop-p, short-oo, stop-ck, short-u, stop-j.
Patterns:
- **Stops.** Both speakers fail p, b, t, ck, g, j almost everywhere (p about 0.01 to 0.07; only Piper d and tiny t pass). Real stops score 0.3 to 0.9 on the same listener. Our stop clips are 0.3 to 0.5 s long, the real ones about 0.1 s (see `speaker_piper/RESULTS.md`), so the listener may be reading a long stop as a vowel or a hiss. That is a hypothesis, not tested here.
- **ch -> sh** for Piper r2b (p(sh) 0.92). ch is fine for Piper round 1 (0.83).
- **Schwa, short-u** near 0 for everything, including the real clips (0.03 and 0.04). The listener report already calls these label noise, so this is not evidence against the speakers.
- Tiny Alice also misses z, zh, cons-r, long-o (0.01 to 0.04), which Piper r2b gets (z 0.86, zh 0.89, long-o 0.85; r 0.49). Both miss cons-l, cons-n (tiny 0.19), short-oo and long-oo.

## 5. What looked broken
- Stops, above. Of the 7 stops (p b t d ck g j), Piper r2b gets only d right and tiny Alice only t.
- Voice dependence of tiny: v03 and v08 lose r-ar, cons-h, long-o, z; one voice's success does not carry to another voice (matches the unseen-pair result in the tiny report).
- No clip is flagged "not a clean sound", while the tiny report says Alice is cleaner than real on harmonics. The listener has no view on noise.
- Piper stochastic sounds (f, s, sh, th, h, x use noise 0.667): only seed 0 was scored. A second seed might move those cells.

## 6. Limits (all of them)
- **Nobody has listened to any clip, real or synthetic.** This is machine opinion only.
- The listener itself is only 51% top-1 on real unseen speakers (64% without SoundScript). With about 47 clips per row, **differences under about 10 points are noise**; the 95% interval of one row is about +-14 points. Per-sound cells are single clips.
- SoundScript (letter-name-like) and the UK-vowel labels in T1 are doubtful; schwa, short-u, short-o and r-er are label-noisy. So some "failures" are the listener's labels, not the speaker's.
- The v4 accept thresholds (0.222 / 0.483) were set on a validation pool that has the VAL leak described in `listener_v4/RESULTS.md` v5.3. At the "10%" threshold the listener accepted 18 to 20% of known-wrong clips on T3. So accept rates here show relative level, not a safe pass/fail.
- Speakers were scored on clips of their own length (Piper r2b lengths), not real-recording lengths. Length moves top-1 by about 9 points for tiny Alice.
- One clip per sound and voice; one Piper seed (seed 0); one tiny file (fp16). The Piper r1 identity (step 5500, fp32) rests on folder naming.
- T1 reference is 3 adult studio-like website speakers, not young children, and no accent close to ours.

## 7. Files
`scores.jsonl` (431 lines: row, sound, v4 top-3 and p(intended), p(not clean), arm D top-1 and p, verifier p), `thresholds.json`, `reuse_check.json`, `clips.jsonl`, `tables.json`, `tables.md` (raw aggregate output). Scripts in `scripts/`: `synth_all.py` and `score_all.py` (run on spark with `~/kamal/sound-garden-listen/venv/bin/python -I`, `HF_HUB_OFFLINE=1 HF_HOME=~/kamal/phonics-model/round2/listener_v4/hf_home`), `aggregate.py`, `build_listen.py` (local). Listening page: `listen/index.html` + `listen/audio/` (141 wavs, 47 sounds x real / Piper r2b / tiny Alice; gitignored by `round2/*/listen/` and `*.wav`). Reference clips there are the first T1 clip per sound by id (a non-SoundScript clip when one exists; it did for all 47).

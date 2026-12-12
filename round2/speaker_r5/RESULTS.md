# Speaker round 5: results

**Nobody has listened to round 5 yet.** Every number below is a machine score. It is a progress meter, not proof that a sound is correct or natural. The owner's ear review (page: `listen/index.html`, saves `speaker_r5_review_<date>.json` into `round2/reviews/`) is the real test.

## What the owner heard in round 4 (ground truth, 188 rows)

- Piper r4: 12 correct, 29 close, 6 wrong (b, g, th-quiet, n, ng, long-oo). "Robotic" on 25.
- Tiny r4: 3 correct, 35 close, 9 wrong (ck, g, sh, th-quiet, v, z, zh, ng, l). "Robotic" on 21.
- Both: g, quiet th, ng wrong. Schwa too long everywhere. Short-oo too long in Piper. Some noise on p, b, qu, z.

## Which machine measures agree with the ear (Spearman, 188 rows)

| Measure | vs verdict | vs "robotic" tick | Use it? |
|---|---|---|---|
| Frozen listener p(intended) | +0.48 (tiny +0.36, Piper +0.54) | +0.20 | yes, for "right sound" |
| Listener p(correct, verifier) | +0.44 | | yes |
| UTMOS | +0.28 (tiny +0.07) | +0.08 | no, weak, blind to robotic |
| DNSMOS sig | +0.29 | | weak |
| hnr | | -0.28 (tiny -0.45) | partly, for robotic |
| h4 (buzz), F0 wobble (std), shimmer | | +0.29 / +0.25 / +0.22 | partly, for robotic |

No machine measure predicts "robotic" well. UTMOS is useless for it. So UTMOS is reported only as a relative number.

One concrete cause found: the training targets (Seed-VC converted clips) have F0 wobble of 295 cents (median); real clips have 146. Both models copy the wobble (Piper r4 416, tiny r4 224-289, human refs 114, ReadingCraft 202).

## Copy-synthesis ladder (real clip -> mel + F0 -> vocoder; 88 human + ReadingCraft clips)

Lower is better for mel L1, MR-STFT, F0 cents, V/UV error. Closer to the real row is better for uv_per, h4, hnr, floor. "Listener" is the frozen listener (it was trained on these real clips, so the real row is inflated).

| Row | Params (M) | utmos | dn_ovr | mel L1 | F0 cents | hnr | floor dB | listener top-1 / p |
|---|---|---|---|---|---|---|---|---|
| real clips | - | 1.94 | 2.30 | 0 | 0 | 17.4 | -36.7 | 0.95 / 0.85 |
| **r4 vocoder (kept)** | 1.43 | 1.41 | 2.22 | 0.451 | 39.6 | 20.1 | -35.6 | 0.81 / 0.63 |
| r5 vocoder: r4 init, retrained on clean speech, 3k steps | 1.43 | 1.39 | 2.06 | 0.501 | 36.2 | 18.5 | -35.0 | 0.75 / 0.64 |
| r5 vocoder, 6k of 12k steps (stopped at 6.4k) | 1.43 | 1.39 | 2.03 | 0.451 | 31.9 | 17.7 | -35.5 | 0.75 / 0.62 |
| scratch 1x (6k of 12k) | 1.43 | 1.39 | 2.22 | 0.862 | 48.0 | 21.0 | -33.4 | 0.45 / 0.35 |
| scratch 2x (6k of 12k) | 2.69 | 1.39 | 2.11 | 0.777 | 38.2 | 19.0 | -30.9 | 0.66 / 0.49 |
| scratch 4x (6k of 12k) | 5.59 | 1.38 | 1.90 | 0.662 | 43.6 | 17.6 | -35.6 | 0.65 / 0.51 |
| HiFi-GAN V3 size (6k of 12k) | 1.47 | 1.38 | 1.82 | 0.555 | ~1000 (does not follow F0) | 9.9 | -30.2 | 0.83 / 0.61 |
| iSTFTNet size (6k of 12k) | 1.43 | 1.37 | 1.80 | 0.579 | ~1000 (does not follow F0) | 9.7 | -29.1 | 0.77 / 0.58 |
| no vocoder: source-filter (own code) | 0 | 1.57 | 2.28 | 0.453 | 40.3 | 24.2 | -35.6 | 0.82 / 0.70 |
| no vocoder: Griffin-Lim | 0 | 1.41 | 1.95 | 0.196 | 54.9 | 10.8 | -34.3 | 0.97 / 0.84 |

What this says, plainly:
- No tiny vocoder got close to the real clips on UTMOS (all 1.37-1.41 vs 1.94). The vocoder is a real part of the "not like a person" gap, and no design or size I could train in the time closed it.
- Size helps from scratch (mel L1 0.86 -> 0.78 -> 0.66 for 1x -> 2x -> 4x) but every scratch row is below r4, which had a longer total schedule. That comparison is not equal-budget (see "not verified").
- Retraining r4 on clean VCTK/Hi-Fi speech with real discriminators matches r4 on mel L1 and tracks pitch better (F0 error 39.6 -> 31.9 cents, hnr 20.1 -> 17.7, closer to real 17.4), but UTMOS and the machine listener did not improve. Not a clear win, so **the r4 vocoder stays**. If the ear says the r5-vocoder clips in the copy section sound less buzzy, finish that run (it was stopped at step ~6400 of 12000; `ck/a1x_ft.pt` on spark).
- The HiFi/iSTFT designs have no pitch oscillator, so they do not follow F0 at all; not usable here.
- Griffin-Lim looks good on mel/listener only because it keeps the real phase-free spectrum; it is large and slow in practice and not a tiny-model option.
- The crude source-filter route beats r4 on UTMOS (1.57) but is too periodic (hnr 24). Worth a closer listen, not built into the export.
- Smallest vocoder close to real: none found. Smallest tested that matches r4 is the same 1.43 M design.

## Tiny speaker, before and after (47 sounds, Alice voice, frozen listener)

| Row | top-1 all 47 | mean p | stops top-1 (8) | stops mean p | hnr | floor dB |
|---|---|---|---|---|---|---|
| round 4 (final4) | 0.60 | 0.40 | 0.50 | 0.35 | 17.9 | -44.0 |
| round 5, natural length (`t5`) | 0.62 | 0.45 | 0.62 | 0.38 | 18.0 | -41.3 |
| round 5, stops padded to 0.45 s with silence (`t5pad`) | 0.62 | 0.46 | 0.62 | 0.43 | 18.5 | -52.8 |

Differences are within noise (about 5-10 points, one clip per sound). Changes made: acoustic model trained on pitch targets smoothed over 15 frames (output F0 wobble median 155 cents vs r4 224; real ~146); sound lengths set from real clips (schwa capped 0.35 s, short-oo 0.40 s, stops and ch keep r4 natural 0.2-0.3 s); r4 fixes kept (fixed burst position, burst weighting, silence gate). Stops can also be padded to 0.45 s with silence, not stretched.

Per-stop listener p, r4 -> r5: b 0.05 -> 0.64, t 0.91 -> 0.87, d 0.63 -> 0.77, ck 0.02 -> 0.03, g 0.01 -> 0.01, j 0.62 -> 0.23, ch 0.16 -> 0.41, p 0.43 -> 0.08 (from earlier run: p and j got worse). **g and ck are still wrong; p and j may have regressed.**

## Wrong sounds: what differs from the reference

- Piper b, g: too bright (centroid ~1000-1100 Hz vs ref 580-620) and short (0.17 s). Only 9 and 14 training clips. Recipe sweep (alt symbol, length 0.5-2x, low-pass 700-1500 Hz, noise) kept listener p at 0.00-0.02 for every variant, so **a recipe cannot fix them; they need more clean b/g data and a retrain** (not done, GPU shared).
- Piper recipe changes that did help: short-oo x0.5 (p 0.07 -> 0.76), th-quiet x0.6 (0.22 -> 0.49), n x0.7 (0.03 -> 0.20), schwa x0.5. Applied in `piper_r5` (changed sounds only are on the page).
- Tiny sh: centroid 2173 Hz vs 3763 (too low, voiced leak). Tiny th-quiet 0.22 s vs 0.44. v, z, zh lack high-frequency noise (>4 kHz -31/-27/-20 dB vs -22/-13/-12). n, ng too bright. l too short (0.37 vs 0.58 s). These are measured, **not fixed** in r5 beyond lengths.

## Chaski crowd clips (CC BY 4.0)

977 consonant clips mapped to our sounds. Strict cut (noise floor, clipping, duration, listener agrees) left 272: h 17, l 32, m 23, n 35, s 29, w 38, y 26, ch 9, sh 38, b 6, ck 3, d 3, j 7, t 6. There are **no folders for g, th, ng, v, z, zh**, so the set cannot help the sounds the owner marked wrong, except sh, l, n and ck (3 clips). Adding them as an extra acoustic-model voice changed nothing measurable (top-1 0.64 vs 0.62). Not used in the final model. Survivors appear as an extra "real crowd recording" reference on the page where one exists. Never used as vocoder targets.

## Export

`round2/speaker_tiny/export/final5/` (on spark; audio and weights are not in git): `tiny_speaker_fp16.onnx` 4.79 MB, `tiny_speaker_fp32.onnx` 9.43 MB, `tiny_speaker_meta.json`, `natural_lengths.json`, `say_example.py`, `export_report.json`. Deterministic fp16 (max diff vs fp32 0.0019), 8 ms for 0.7 s of speech on one CPU thread (RTF 0.011). Whole speaker under the 8 MB target. It is final4's vocoder with the r5 acoustic model and lengths.

## Listening page

`listen/index.html` (55 cards, nothing pre-marked). Per sound: human reference, ReadingCraft reference, Chaski clip where one survived, then round 4 tiny, round 5 tiny (stops also padded), Piper r4, Piper r5 (changed sounds only). Last section "copy01-08": 8 real clips through the r4 vocoder, the r5 retrained vocoder, the 2x scratch vocoder and the source-filter. Save the review as `speaker_r5_review_<date>.json` in `round2/reviews/`.

## Not verified / not done

- No human has listened. Listener, UTMOS and DNSMOS agree with the ear only weakly.
- Scratch ladder rows were stopped at 6000 of a 12000-step cosine schedule to free the shared GPU, and r5-retrain at ~6400 of 12000; the scratch rows are not equal-budget against r4. The 8x, multi-band (PQMF), 128-mel and 24 kHz rows were not trained (24 kHz data was only available at 22 kHz). WORLD could not be built (no Python headers); an own source-filter was used.
- One clip per sound and voice; differences under about 10 points are noise.
- Piper b/g not retrained. g, ck, ng, th-quiet, v, z, zh, sh in tiny are still likely wrong. "Robotic" is not shown to be reduced.
- Success measure is the owner's count of "robotic" ticks and "correct" verdicts in the r5 review.

# Speaker round 10: Piper/VITS on VCTK + isolated sounds (flag "alone" / "word")

**Nobody has listened to any round 10 clip.** Every number is a MACHINE score (listener v6 verifier on 47 sounds, two speakers: `vctk_p225` and `iso_v03`). The verifier under-counts on this voice (round 9: ear 29/47 correct, published threshold accepts 14/29 correct). Two thresholds are reported: old 0.698 (continuity) and **0.380, recalibrated on round 9 x4 vs Kamal's 29/18 labels (24/29 correct and 3/18 wrong accepted there; fitted on the same 47 labels, provisional until a held-out ear review)**. espeak wav2vec2 was not used (AUC 0.58 vs v6 0.83, research/08).

## Route (chosen once)
Piper-medium VITS (22.05 kHz, 1024 FFT, hop 256, 80 mel, fmax 11025; round 9 used fmax 8000), multi-speaker (132 speakers: 109 VCTK + 23 isolated-clip voices), warm start from the alba medium checkpoint (licences in DATA.md), alignment learned inside VITS (monotonic alignment search), HiFi-GAN decoder trained jointly (no separate vocoder). Reason for this route and not round 9's own tiny model: round 2 measured 19.5 MB int8 and RTF 0.15, round 9 was 30.9 MB and RTF 5. Ids: espeak en-gb phonemes (offline labels only) mapped to alba ids, flag token 250 (alone) / 251 (word) after the start symbol.

## Runs (steps count generator + discriminator, 2 per batch of 32)
| run | what | state |
|---|---|---|
| A | alba start, VCTK 16,092 rows + round-9 public isolated 5,544 rows (2.9:1), lr 1e-4, no MRD | stopped at 4000 (3 flat scores) |
| B | A + MRD discriminator | stopped at 500 (memory rule, slowest) |
| C | alba start, 4.4:1 + 106 ear-approved voice-converted takes | stopped at 1000 (memory rule; G replaces it) |
| G | from A step 3500, lr 5e-5, VCTK 16,092 : isolated 4,741 (3.4:1) = round-9 set (repeat 1, wrong-18 x2) + aug_safe 2,507 once + vc_aug 106 takes x8. INTERNAL tier | stopped at 4000 (plateau); best = step 3000 |
| H | G data + MRD from A step 4000 | stopped at 500 (memory rule) |
| J | from G step 3000, G data + 216 harvest clips x2 (3 shared speaker slots), 3.1:1. INTERNAL tier | see below |

## Scores (recal 0.380 count of 47 / of 18 ear-wrong; old-threshold count; mean verifier; top-1)
| snapshot | vctk_p225 | iso_v03 |
|---|---|---|
| A1000 | 12 / 2; old 4; 0.27; 0.13 | 19 / 7; old 10; 0.37; 0.21 |
| A2000 (stops 0.12 s) | 26 / 7; old 13; 0.46; 0.36 | 26 / 7; old 10; 0.44; 0.32 |
| A3000 (stops 0.12 s) | 31 / 9; old 15; 0.51; 0.38 | 24 / 7; old 14; 0.46; 0.32 |
| A4000 | 29 / 10; old 14; 0.46; 0.36 | 28 / 7; old 16; 0.49; 0.43 |
| G1000 | 33 / 11; old 21; 0.58; 0.53 | 29 / 8; old 19; 0.55; 0.51 |
| G2000 | 29 / 7; old 22; 0.54; 0.51 | 29 / 8; old 21; 0.55; 0.51 |
| G3000 (best) | 34 / 11; old 23; 0.58; 0.53 | 31 / 10; old 24; 0.56; 0.49 |
| G4000 | 33 / 11; old 18; 0.55; 0.40 | 32 / 11; old 20; 0.56; 0.49 |
| J1000 | 34 / 10; old 20; 0.56; 0.51 | 31 / 9; old 21; 0.55; 0.53 |
Round 9 reference on the same recalibrated rule (x4, the clips Kamal heard): 27 / 3 (24 of the 29 ear-correct + 3 of the 18 ear-wrong).
Whisper base words (20 words/blends): 1-5 of 20 at every snapshot (weak judge, no trend).

## A vs G on the 18 ear-wrong sounds (the question that matters)
Mean verifier over both speakers, default synthesis settings: **A4000 0.365 (8 of 18 above 0.38), G3000 0.494 (10 of 18), G4000 0.509 (11 of 18), J1000 0.460 (11 of 18)**; the other 29 sounds: A 0.548, G3000 0.615, G4000 0.584, J1000 0.617. So the new isolated data (aug_safe, vc_aug) gives a modest machine gain, mostly p, z, r-air, h, zh; single sounds swing a lot between checkpoints (v 0.71 / 0.27 / 0.09, zh 0.16 / 0.73 / 0.59), so no per-sound claim below about 0.3 is firm. **Still failing in every checkpoint: g (0.12-0.22), f (0.13-0.30), qu (0.00), ng (0.06-0.17), quiet th (0.01-0.32), voiced th (0.08-0.38).** aw-au has no isolated clip at all, so its score is not informative.

## Inference findings (no retraining)
- Stop length: bare stops synthesized at 0.35 s scored about 0 for p t k g; at 0.12 s b t d ck pass (0.62-0.9). The model is trained on real stops that are 0.1 s long; a long target stretches the closure. Default now 0.12 s. A schwa after the stop (research/09 item 7) was worse by v6 (p b t ck near 0), because v6 was trained on bare sounds; not adopted, the ear may differ.
- Duration x noise sweep, 7 durations x 4 noise settings x 2 seeds x 2 speakers x 16-18 sounds, settings chosen on vctk_p225 and tested on iso_v03: A4000 27 -> 31 of 47 (wrong-18 passing 7 -> 10); G3000 30 -> 33 (10 -> 13). Gains: p (0.08 s), g (0.08 s, noise 0.8), h/zh/ng/th/r/w. f best 0.41 at 0.08 s noise 0.3, so the "high noise for fricatives" idea did not help f; noise 0.8-1.0 helped zh, ng, qu a little. These are machine-chosen settings (selection bias remains); the ear decides. File: `res/sweepG3000/best_settings_vctk_p225.json` (spark).

## Size and speed (G step 3000, speaker baked in, int8)
fp32 multi-speaker 77.4 MB / int8 23.2 MB (over budget). Baking one speaker into the graph (sid constant folded) gives **fp32 63.0 MB, int8 18.8 MB**, real-time factor **0.042 on one spark CPU thread, 0.51 on one laptop CPU thread** (47 short sounds; short clips carry fixed overhead). Folded int8 v6: 29/47 (12 of the 18) against 31/47 fp32 for the same speaker/settings: quantisation costs about 2 sounds. Not verified by ear.

## Calibration against the ear (round 9 clips, Kamal's 29/18 labels; research/08 experiment)
v6 raw score: AUC 0.83 (A 0.87, B 0.80); recal threshold 0.380: 24/29 correct, 3/18 wrong accepted (A); published thresholds 0.698/0.793: 14/29 + 1 wrong and 12/29 + 0 wrong; references accepted 43/47 (recal) vs 38 and 33. espeak wav2vec2: AUC 0.58, rejects 12 of 47 human references: not used. So a round 10 count of about 30/47 at 0.380 is the same level as round 9's 27/47 on the same rule; the machine says "not clearly worse, a little better on the weak sounds", it cannot say more.

## Not done
Own tiny model route, MB-iSTFT-VITS, Vocos, LibriTTS-R, from-scratch VCTK-only run, MRD comparison (B and H stopped early). The vocoder fricative test (research/09 item 1) was answered from round 9's copy-synthesis result instead of re-run.

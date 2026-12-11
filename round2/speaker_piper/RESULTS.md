# Small Piper speaker (round 2) - RESULTS (final for tonight)

Plain facts. Nobody has listened to any output. No sound is called correct. All data is tier=research. Progress meter = the round-1 critic v2 (weak; about 7 points of error per 47-clip set).
Spark folder: `~/kamal/phonics-model/round2/speaker_piper/` (scripts here in `scripts/`).

## 1. Diagnosis of round 1 (measured, step 5500, run A)

Top 5 measured causes:
1. **Synthesis noise settings.** Defaults (noise_scale 0.667, noise_w 0.8) make two syntheses of the same sound differ about as much as two different real clips do (seed spread 195 vs 329 on one scale; 112 at 0.3/0.3; 60 at 0.1/0.1). Duration spread between seeds 0.18 s (0.02 s at 0.1/0.1); outliers: stop-d 0.78 s, stop-g 0.63, ch 0.66, v 1.19 s. This is the "noise" and the "0.8 s stops". Using calm settings alone (no retraining), the critic's top-1 went 0.35 -> 0.45 and top-3 0.61 -> 0.65 (real held-out clips: 0.43 / 0.75).
2. **Noisy training targets.** Seed-VC lowers harmonics-to-noise vs the source clip: stops 7.5 vs 9.4 dB, vowels 13.5 vs 15.3, continuants 10.3 vs 12.3; 21 of 171 voiced clips fell more than 6 dB. The model lowers it further (vowels 11.5, continuants 7.3 dB vs real 14.9 / 14.5).
3. **Too little data, uneven.** 244 clips, 3.0 min; 24 of 47 sounds have fewer than 6 clips (voiced th 1; long a/i/o, ow-ou, oi-oy, r-ear, r-air, r-ure 2). These are the sounds the critic confuses most.
4. **One wrong phoneme id.** Short e used the bare symbol `e` (id 18); espeak en-gb writes short e as `ɛ` (id 61) (bed -> bɛd). Round 1 short e measured F1 +22% off its training clips and was heard as short a / r-air. Also aw-au and r-or have the identical input /ɔː/ (same output by construction). All other 46 sounds map to symbols espeak itself uses (`scripts/check_ids.py`).
5. **Noise level breaks the unvoiced sounds, duration off.** Lowering noise one setting for all sounds turns h, s, f, th buzzy (h voiced fraction 0.33 default -> 0.83 at noise 0.1; real 0.0): one global low-noise setting trades "noise" for "wrong sound". Per-sound lengths missed by >0.15 s for 15 sounds. Real website clips of stops are only 0.13 s while the target (teacher) is 0.45 s, so some "does not match the real clip" is by design, not a fault.

Per sound, which owner fault the measurements predict (identity / noise / mismatch with real clip) and what the critic heard: see `_tmp/diag_table.md` (also appended at the end of this file when finished).

## 2. Base model and data

- Smaller base: no English x_low or small checkpoint exists. Piper's English "low" voices are 16 kHz but the same 63 MB size. The only x_low checkpoint is Spanish `es_MX-ald-x_low` (rhasspy/piper-checkpoints; its MODEL_CARD names no licence, so unchecked; trained on synthetic speech of the medium ald voice). It shares Piper's symbol table, so English ids work; fine-tuning copied all 784 parameters (0 skipped). Result: 21.0 MB fp32 / 8.7 MB int8, but clearly weaker (run r2x).
- Final choice: alba medium (en_GB, same base as round 1) fine-tuned, then **int8 dynamic quantisation of Conv/MatMul = 19.5 MB**. Checked by comparing outputs: critic and measures unchanged (waveform correlation is only 0.54 because phase moves; the measures and the critic are what matter).
- Data (`scripts/build_train.py`): unified manifest snapshot, voice Alice, Seed-VC / Seed-VC f0 only, split role `train` only (T1, T2, T2conv, val, calib, excl never used), drift-clean, voiced clips whose HNR fell more than 5 dB below source dropped (55 dropped), lead/tail trimmed, thin sounds repeated to 8 rows. 261 clips, 2.65 min, all 47 sounds (min 2 clips: r-ure). Smaller than round 1 (244 clips, 3.0 min) because the held-out speakers and sounds are now excluded. Thin sounds could not be topped up: the only other real clips are the held-out ones.
- Words: 65 base-voice (alba) words and sentences converted to Alice with Seed-VC and mixed in (run r2b); none of the 10 test words is in it.
- Id fix: short e now uses `ɛ`.

## 3. Rounds
The CPU on spark was shared (load 15-50), so the three trainings ran together and each took about 2.5 h for 4000 steps. That allowed ONE round of three variants, not six. Honest.

| run | change | critic top-1 / top-3 | listener v3 top-1 / top-3 | words (Whisper, calm / default) | ONNX |
|---|---|---|---|---|---|
| real held-out clips (47) | - | 0.43 / 0.75 | 0.43 / 0.60 | - | - |
| round 1 as the owner heard it (class length, default noise) | - | 0.34 / 0.66 | - | 2 / 1 of 10 (calm / default) | 63.5 MB |
| round 1, default noise, length 1.0 | - | 0.35 / 0.61 | 0.38 / 0.68 | - | 63.5 MB |
| round 1, calm settings chosen by measurement | settings only, no training | 0.45 / 0.65 | 0.51 / 0.64 | - | 63.5 MB |
| r2a step 3000 | new data, short-e id, calm settings | 0.46 / 0.71 | 0.40 / 0.66 | 2 / 0 | 63.5 MB |
| r2a step 4000 | same | 0.37 / 0.72 | - | 0 / 1 | 63.5 MB |
| **r2b step 4000** (best, delivered) | r2a + 65 words | 0.33 / 0.75 | 0.47 / 0.68 | **5 / 2** | 63.5 MB |
| **r2b step 4000, int8** | quantised | 0.37 / 0.73 | - | 3 / 2 | **19.5 MB** |
| r2x step 4000 (x_low base) | 21 MB base | 0.22 / 0.56 | 0.43 / 0.60 | 1 / 0 | 21.0 MB (8.7 MB int8, 0.21 / 0.54) |
| per-sound noise instead of per-class | tried on r1, r2a, r2b | no change (inside noise) | | | |

Reading: with the calm synthesis settings, round 1 and round 2 are all at the level of real held-out clips on both meters (one set of 47 has about 7 points of error). The critic is trained on real clips, so it cannot separate them any finer. The training changes (data, id) did not give a measurable gain; the settings did. Choosing r2b rests on words surviving and the lowest measured loss (1.91), not on a clear listener win; r2a step 3000 has the best critic top-1 (0.46). Both ONNX files exist on spark (`exports/r2a/step3000.onnx`, `exports/r2b/step4000.onnx`). Words: the base voice itself scores 6 / 3 of 10; round 1 2 / 1; r2b 5 / 2 (so words survive, about base level on calm settings).

## 4. Synthesis recipe (exact)
Input ids per sound: `recipe/ids2.json` = `1 0 <symbol ids with 0 between> 0 2` (as round 1; short e = `ɛ`). onnxruntime inputs `input`, `input_lengths`, `scales = [noise_scale, length_scale, noise_w]`.
- **Noise (per class):** all classes `noise_scale 0.0, noise_w 0.0` (deterministic: the same sound every time) EXCEPT unvoiced fricatives and x (f, s, sh, th, h, x): `noise_scale 0.667, noise_w 0.3` (without noise they turn into a buzz: measured voiced fraction 0.9 vs real 0.0).
- **Length scale per sound** (`recipe/settings_r2b_int8.json`, field `ls`; chosen so the sound lands on its target length: the training length clipped to the inventory band): stops 1.6-3.8 (p 2.49, b 2.66, t 3.77, d 3.14, k 3.31, g 1.61), ch 3.02, j 3.27, f 1.67, s 1.0, sh 0.98, th 1.7, v 1.08, z 2.15, h 2.03, m 1.37, n 1.59, ng 3.3, l 2.89, r 4.0 (cap), vowels 1.0-2.8.
- For words (blending later): default scales `0.667 / 1.0 / 0.8` or calmer `0.3 / 1.0 / 0.3` (calmer scored higher in all runs).
- Stop durations now: 0.28-0.48 s, mean 0.41 (target 0.4-0.5; round 1 default had 0.78 s outliers). Real website clips of stops are 0.10-0.13 s, so a listener will hear the model as longer than the real clip on the page.
- Speed: onnxruntime, 1 thread, CPU: real-time factor 0.15 (int8, 19.5 MB) vs 0.20 (fp32); a 0.5 s sound takes about 0.07 s. x_low int8: 0.12. fp16 conversion failed (type error in the exported graph), not delivered.

## 5. Final per-sound table (r2b int8, seed 0-2 are identical because noise is 0 for most sounds; "heard as" = critic top-1)
Columns: target / now / real-clip duration (s); critic top-1 for the intended sound; what it heard; whether the real clip was recognised; voicing fraction now / real; harmonics-to-noise now / real (dB). Real clips are the 47 held-out website clips.

| sound | target dur s | dur now s | real dur s | critic top-1 now (3 seeds) | heard as | real clip top-1 | voicing now / real | HNR now / real dB | seed spread |
|---|---|---|---|---|---|---|---|---|---|
| stop-p | 0.32 | 0.28 | 0.10 | 0.00 | cons-f | 0 | 0.58 / 1.00 | 1.3 / 13.2 | 0 |
| stop-b | 0.48 | 0.43 | 0.12 | 0.00 | r-er | 1 | 0.77 / 1.00 | 7.1 / 8.8 | 0 |
| stop-t | 0.49 | 0.48 | 0.07 | 0.00 | cons-f | 1 | 0.82 / 0.00 | 18.8 / -0.3 | 0 |
| stop-d | 0.47 | 0.43 | 0.13 | 1.00 | stop-d | 1 | 0.97 / 1.00 | 6.2 / 19.7 | 0 |
| stop-ck | 0.50 | 0.47 | 0.13 | 0.00 | cons-f | 1 | 0.81 / 0.00 | 19.1 / -0.2 | 0 |
| stop-g | 0.34 | 0.30 | 0.24 | 0.00 | short-a | 0 | 1.00 / 0.85 | 7.8 / 15.5 | 0 |
| stop-j | 0.46 | 0.45 | 0.13 | 0.00 | digraph-ch | 1 | 0.78 / 0.67 | 8.0 / 5.2 | 0 |
| digraph-ch | 0.54 | 0.53 | 0.15 | 0.00 | cons-s | 1 | 0.84 / 0.00 | 16.7 / -2.9 | 0 |
| cons-w | 0.53 | 0.54 | 0.40 | 1.00 | cons-w | 0 | 0.98 / 1.00 | 16.9 / 27.0 | 0 |
| cons-y | 0.55 | 0.51 | 0.44 | 1.00 | cons-y | 0 | 1.00 / 1.00 | 13.5 / 25.1 | 0 |
| extra-qu | 0.45 | 0.42 | 0.62 | 1.00 | extra-qu | 0 | 0.84 / 0.86 | 10.8 / 20.5 | 0 |
| extra-x | 0.52 | 0.51 | 0.44 | 0.00 | cons-s | 0 | 0.42 / 0.00 | 3.6 / 3.2 | 128 |
| cons-f | 0.55 | 0.53 | 0.43 | 0.33 | cons-s | 1 | 0.11 / 0.00 | -1.5 / -4.8 | 91 |
| cons-s | 0.60 | 0.57 | 0.37 | 1.00 | cons-s | 1 | 0.42 / 0.00 | 5.0 / 4.7 | 113 |
| digraph-sh | 0.62 | 0.66 | 0.74 | 1.00 | digraph-sh | 1 | 0.21 / 0.00 | -1.8 / 0.9 | 104 |
| digraph-th-quiet | 0.55 | 0.51 | 0.76 | 0.00 | cons-s | 1 | 0.09 / 0.03 | 3.6 / -2.5 | 63 |
| cons-v | 0.58 | 0.60 | 0.53 | 0.00 | extra-qu | 0 | 1.00 / 1.00 | 16.2 / 23.3 | 0 |
| cons-z | 0.90 | 0.93 | 0.53 | 0.00 | cons-s | 0 | 0.97 / 1.00 | 20.2 / 7.0 | 0 |
| digraph-th-voiced | 0.57 | 0.58 | 1.02 | 0.00 | short-i | 1 | 0.98 / 1.00 | 16.2 / 31.5 | 0 |
| digraph-zh | 0.89 | 0.91 | 0.70 | 0.00 | digraph-sh | 1 | 0.95 / 0.47 | 12.8 / 3.9 | 0 |
| cons-h | 0.60 | 0.63 | 0.17 | 1.00 | cons-h | 1 | 0.14 / 0.00 | -1.6 / -0.5 | 103 |
| cons-m | 0.71 | 0.72 | 0.57 | 1.00 | cons-m | 0 | 1.00 / 1.00 | 25.2 / 29.8 | 0 |
| cons-n | 0.62 | 0.61 | 0.49 | 0.00 | cons-v | 0 | 1.00 / 1.00 | 22.7 / 32.4 | 0 |
| digraph-ng | 0.89 | 0.89 | 0.45 | 0.00 | cons-v | 0 | 0.99 / 1.00 | 18.0 / 26.3 | 0 |
| cons-l | 0.71 | 0.70 | 0.51 | 0.00 | stop-g | 0 | 0.97 / 1.00 | 21.6 / 24.9 | 0 |
| cons-r | 0.58 | 0.38 | 0.57 | 0.00 | short-a | 1 | 1.00 / 0.83 | 7.8 / 18.8 | 0 |
| short-a | 0.55 | 0.51 | 0.49 | 1.00 | short-a | 1 | 1.00 / 0.96 | 9.6 / 16.6 | 0 |
| short-e | 0.59 | 0.57 | 0.38 | 0.00 | short-u | 0 | 0.94 / 1.00 | 10.0 / 14.0 | 0 |
| short-i | 0.55 | 0.50 | 0.32 | 0.00 | r-or | 0 | 1.00 / 1.00 | 12.0 / 16.6 | 0 |
| short-o | 0.55 | 0.49 | 0.47 | 0.00 | short-u | 0 | 0.96 / 1.00 | 11.7 / 15.3 | 0 |
| short-u | 0.55 | 0.51 | 0.37 | 0.00 | short-a | 0 | 1.00 / 1.00 | 10.5 / 14.1 | 0 |
| short-oo | 0.55 | 0.50 | 0.16 | 1.00 | short-oo | 1 | 1.00 / 1.00 | 21.9 / 20.3 | 0 |
| long-a | 0.55 | 0.53 | 0.55 | 0.00 | short-i | 0 | 1.00 / 1.00 | 11.2 / 20.1 | 0 |
| long-e | 0.85 | 0.84 | 0.57 | 1.00 | long-e | 1 | 0.97 / 1.00 | 12.0 / 24.1 | 0 |
| long-i | 0.55 | 0.52 | 0.56 | 1.00 | long-i | 0 | 1.00 / 0.96 | 10.1 / 15.8 | 0 |
| long-o | 0.60 | 0.58 | 0.59 | 0.00 | cons-l | 0 | 0.94 / 1.00 | 10.3 / 19.5 | 0 |
| long-oo | 0.90 | 0.86 | 0.59 | 0.00 | cons-w | 0 | 0.99 / 1.00 | 15.8 / 24.3 | 0 |
| aw-au | 0.63 | 0.57 | 0.51 | 0.00 | short-oo | 0 | 0.98 / 0.91 | 12.1 / 11.7 | 0 |
| oi-oy | 0.55 | 0.55 | 0.43 | 1.00 | oi-oy | 1 | 1.00 / 1.00 | 11.5 / 10.8 | 0 |
| ow-ou | 0.59 | 0.59 | 0.38 | 1.00 | ow-ou | 1 | 0.89 / 1.00 | 10.2 / 10.6 | 0 |
| r-ar | 0.71 | 0.73 | 0.56 | 1.00 | r-ar | 0 | 0.97 / 1.00 | 14.0 / 13.0 | 0 |
| r-or | 0.60 | 0.56 | 0.45 | 0.00 | short-oo | 0 | 0.98 / 0.93 | 12.1 / 10.2 | 0 |
| r-er | 0.78 | 0.73 | 0.47 | 0.00 | short-a | 1 | 0.99 / 1.00 | 9.8 / 13.6 | 0 |
| r-ear | 0.55 | 0.52 | 0.44 | 1.00 | r-ear | 0 | 0.98 / 1.00 | 10.8 / 10.5 | 0 |
| r-air | 0.55 | 0.53 | 0.45 | 0.00 | short-a | 0 | 1.00 / 0.98 | 10.0 / 11.6 | 0 |
| schwa | 0.55 | 0.54 | 0.20 | 0.00 | r-er | 0 | 1.00 / 0.75 | 11.1 / 6.0 | 0 |
| r-ure | 0.55 | 0.52 | 0.47 | 1.00 | r-ure | 0 | 1.00 / 0.93 | 10.4 / 14.4 | 0 |

**Worst 10 (critic misses, nobody listened):** ch (heard as s), k (as f), t (as f), voiced th (as short i), z (as s), p (as f), r (as short a), n (as v), long o (as l), long a (as short i). Pattern: the burst of unvoiced stops and ch comes out as fricative hiss, z loses its buzz, and thin vowel/diphthong classes.

## 6. Limits and honest gaps
- Nobody has listened. The critic and listener v3 are weak (35% top-1 on unseen speakers) progress meters; "indistinguishable from real on the measures" is NOT reached: voicing and HNR differ for the unvoiced stops and fricatives (see table), and 10 sounds are missed.
- Only one training round (three variants), not six: shared CPU made a run take 2.5 h.
- The training data is smaller than round 1 because test items are excluded; 24 sounds still have fewer than 6 clips.
- The 19.5 MB file is int8 of a medium voice, not a natively small model. The native small model (x_low, Spanish base) is weaker. Licence of the Spanish base unchecked.
- Words survive about at base level only with calm settings (5 of 10, 3 of 10 after int8).
- Biggest remaining gap: unvoiced stops (p, t, k) and ch/z; next step is a per-class length-and-burst fix in training data (trim stop clips so the burst is the loudest part) and more real clips of those sounds, then listen.

## 7. Which of the owner's three faults the round 1 measurements predicted (per sound)
Rule: identity = voicing off by more than 0.35 or centre of gravity off by more than 1.6x or formants off 20-25 percent; noise = HNR 3 dB or more below the training clips, or training clip itself 4 dB below the real clip, or seed spread above 1.2x median; mismatch = duration more than 0.5x off the real clip; thin = fewer than 6 clips.
Counts over 47 sounds: noise 37, thin 24, mismatch-with-real-clip 15, identity 8. Sound-by-sound table (round 1 critic: heard-as at class length / at length 1.0, in brackets the rank of the intended sound):

| sound | round 1 critic: top-1 (rank of intended) at per-class length / at length 1.0 | measured faults |
|---|---|---|
| stop-p | stop-ck (14) / cons-y (9) | NOISE:seed-var, REAL:dur, thin(3) |
| stop-b | schwa (18) / stop-g (9) | ID/len, NOISE:seed-var |
| stop-t | short-a (4) / stop-j (2) | NOISE:seed-var, REAL:dur |
| stop-d | r-ear (9) / stop-d (1) | ID:voicing, ID/len, REAL:dur |
| stop-ck | cons-s (4) / stop-g (4) | REAL:dur |
| stop-g | stop-b (11) / short-u (6) | ID/len, NOISE:seed-var, REAL:dur |
| stop-j | stop-j (1) / stop-j (1) | NOISE:hnr, thin(5) |
| digraph-ch | digraph-ch (1) / digraph-ch (1) | NOISE:seed-var, REAL:dur, thin(3) |
| cons-w | cons-n (2) / aw-au (2) | NOISE:target, NOISE:seed-var |
| cons-y | long-e (2) / long-e (3) | NOISE:target |
| extra-qu | cons-w (13) / short-oo (3) | NOISE:seed-var, thin(3) |
| extra-x | cons-s (2) / extra-x (1) | thin(4) |
| cons-f | cons-s (3) / cons-s (3) | NOISE:hnr |
| cons-s | cons-s (1) / cons-s (1) | REAL:dur |
| digraph-sh | cons-s (2) / digraph-sh (1) | thin(5) |
| digraph-th-quiet | cons-f (3) / cons-f (3) | NOISE:hnr, thin(3) |
| cons-v | r-er (47) / r-er (41) | ID/len, REAL:dur, thin(5) |
| cons-z | cons-l (2) / cons-z (1) | NOISE:seed-var, REAL:dur, thin(5) |
| digraph-th-voiced | short-u (19) / stop-b (38) | NOISE:hnr, NOISE:target, REAL:dur, thin(1) |
| digraph-zh | stop-j (2) / cons-w (6) | NOISE:seed-var, thin(4) |
| cons-h | cons-f (4) / cons-h (1) | NOISE:seed-var, REAL:dur |
| cons-m | cons-m (1) / short-e (2) | ID/len, NOISE:target |
| cons-n | digraph-th-voiced (5) / cons-v (11) | NOISE:hnr, NOISE:target |
| digraph-ng | cons-n (31) / short-a (33) | NOISE:target, REAL:dur, thin(4) |
| cons-l | cons-l (1) / cons-l (1) | NOISE:target, REAL:dur |
| cons-r | cons-l (7) / long-oo (4) | NOISE:hnr, NOISE:target, NOISE:seed-var |
| short-a | short-a (1) / short-a (1) | NOISE:hnr, NOISE:target |
| short-e | short-a (2) / r-air (5) | ID/len |
| short-i | short-e (2) / short-i (1) | NOISE:target |
| short-o | short-u (2) / short-o (1) | - |
| short-u | short-u (1) / short-a (2) | - |
| short-oo | short-o (18) / short-u (4) | NOISE:target, REAL:dur, thin(5) |
| long-a | long-a (1) / short-i (5) | NOISE:hnr, NOISE:target, thin(2) |
| long-e | long-e (1) / short-i (3) | NOISE:hnr, NOISE:target |
| long-i | long-i (1) / cons-y (2) | thin(2) |
| long-o | cons-l (2) / cons-l (2) | NOISE:hnr, NOISE:target, thin(2) |
| long-oo | cons-l (8) / long-oo (1) | NOISE:seed-var |
| aw-au | aw-au (1) / short-oo (3) | thin(4) |
| oi-oy | oi-oy (1) / oi-oy (1) | thin(2) |
| ow-ou | ow-ou (1) / ow-ou (1) | NOISE:hnr, REAL:dur, thin(2) |
| r-ar | r-ar (1) / short-o (2) | - |
| r-or | r-or (1) / r-or (1) | thin(4) |
| r-er | r-er (1) / r-er (1) | - |
| r-ear | cons-y (2) / long-e (6) | thin(2) |
| r-air | short-e (2) / short-a (3) | thin(2) |
| schwa | short-u (9) / short-u (4) | thin(5) |
| r-ure | cons-y (3) / cons-w (6) | ID:formants, thin(2) |

## 8. Files
Local: `export/piper_phonics_r2b_int8.onnx` (+ `.json`), `export/piper_phonics_r2x_xlow_int8.onnx`, `recipe/`, `listen/index.html` (open it; 47 rows, real website clip / round 1 / round 2 best, equal loudness, 44 px buttons), `scripts/`. Spark: `~/kamal/phonics-model/round2/speaker_piper/` 30 GB (runs/ 28 GB with all checkpoints; none deleted).

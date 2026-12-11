# Tiny speaker: results

Research tier, internal. Run 2026-12-11 to 12-12. **Nobody has listened to any output, so no sound is called correct.** Every score below comes from machines. The only human signal is the owner's round 1 comment: some sounds wrong, audible noise, output not matching the real clip. So clean output and sound identity were the priorities.
Honest summary: the model is small and fast and its voiced sounds are now clean and periodic, but **sound identity is not good enough** (listener top-1 0.42 for the Alice voice vs 0.29 for real clips on the same weak listener, and 0.05 for sound+voice pairs never seen together).

## Design (what and why)
One model, one ONNX graph: `(sound ids, frames per sound, voice id, method id) -> waveform` at 22.05 kHz.
- Acoustic part (0.62 M params): sound embedding + voice embedding + "progress" features (position inside the sound, frames from start and from end) -> 6 dilated conv blocks with voice-conditioned scaling -> 80-bin log-mel plus a predicted pitch track (log F0 and voiced flag). Length is given, so no alignment model and no duration model. A list of sounds works the same way (sequence of tokens, each with its own length); a 3-sound call runs in the ONNX but its quality was not tested.
- Vocoder (1.43 M params): small Vocos-style net (ConvNeXt blocks + inverse-STFT head, written with plain matrix ops so ONNX exports cleanly). It takes mel + pitch track. **In voiced frames a bank of 48 sine oscillators driven by the pitch track carries everything below 4 kHz (the inverse-STFT branch is switched off there), so voiced sounds are periodic by construction.** Pretrained on 9 h of LibriTTS (CC BY 4.0, dev-clean), then fine-tuned on our clips with a small GAN (multi-resolution spectrogram discriminator), mel L1, multi-resolution STFT and an extra 2048-point STFT term that rewards harmonics.
- **No sampling noise at synthesis**: the output is deterministic (same input, same wave). Chosen because the owner heard noise in round 1.
- "Method id" is a nuisance input: converted clips from different voice-conversion tools carry different artefacts, so the model can separate them; at synthesis use `none` (real-style) or `seedvc` (Alice-style).
- Training augmentation: "hold-stretch" (keep first 4 and last 6 frames, stretch the middle 0.6x to 1.7x) so lengths never seen still keep a sharp start and release. Sampling weight 1/sqrt(clips per sound). First and last 4 frames count 3x in the mel loss (bursts).
- Size: 2.06 M params. ONNX fp32 9.39 MB, fp16-weights 4.76 MB (weights stored in half precision, maths in fp32). One CPU thread on spark: about 8 ms for a 0.7 s sound, real-time factor 0.011 (both files). ONNX vs PyTorch, largest sample difference: 7e-5 (fp32), 0.025 (fp16 weights, on a peak of 0.6; the oscillator phases amplify the weight rounding, so use fp32 if exact match matters). Same input always gives the same wave (checked).

## Data
- `round2/data/manifest.jsonl` (1403 rows: 315 real, 1088 converted) and the official split `round2/listener/splits.json`. Never trained on: T1 (real clips of 3 website voices: wh_r001, wh_j001, wh_g002, 102 clips) and T2 (teacher voice, 5 sounds, 11 clips + 125 converted copies) and everything converted from T1 sources. Drift-flagged clips skipped.
- My own filters: converted clips dropped when HNR fell more than 6 dB or the noise floor rose more than 12 dB versus the source clip, when too short or long (<0.08 s, >1.8 s), or when the source clip is not in the manifest. 660 of 1403 rows dropped in total (knnvc 146/160, openvoice 153/160, praat 126/160, chatterbox 61/68; seedvc 79/297; real 18/315). **Training set: 458 clips, 14 voices, all 47 sounds.**
- **Label check before training: sound id of all 1403 rows vs the round 1 manifests, file names and source clips: 0 contradictions; 46 converted short-e rows have a source clip that is not in the manifest, so their label cannot be verified (dropped).**
- Extra held-out takes: one take of each (sound, voice) pair with 2+ real takes (21 clips) and the Alice conversions of the same sources (16); (sound, voice) pairs of emma and bella never trained (part of "pair_conv").
- Vocoder pretraining: LibriTTS dev-clean, 9.0 h (CC BY 4.0), resampled to 22.05 kHz.

## Scoring tools
MCD = DTW mel-cepstral distortion on DCT 1-13 of my log-mel (so approximate, only comparable inside this table). MR-STFT = multi-resolution STFT distance. HNR and noise floor use the gate code (Praat); noise floor = 10th-percentile frame level re peak, a weak measure (silence padding makes it very low). Listener: **v3** (`round2/listener/model_real_conv.pt`, 29% top-1 on real unseen-speaker clips, a progress meter only) and the round 1 critic v2. v4 has no exported model yet, so it was not used. Neither listener was trained on model output. Caveat: both listeners saw the held-out "take" and "pair" real clips in their own training, so "real_take" scores (1.00) are inflated; use T1 (real_val) as the fair real reference.
The floor for "same sound, same voice, another take" is MCD 30.3 / MR-STFT 2.24 (26 pairs).

## Rounds (gauntlet loop; 5 rounds + 1 side test, stopped at the time limit; the early rounds used my own first split and are marked)
| round | change | biggest gap measured before the change | before -> after |
|---|---|---|---|
| 1 (own split) | baseline: acoustic model + mel-only vocoder | voiced sounds noisy: HNR 3.9 dB vs 13.5 real; weak stop bursts (rise 27-33 dB vs 46-50) | Alice voice, critic v2: top-1 0.32 / top-3 0.62 (Piper round 1: 0.34 / 0.66; real 0.43 / 0.74) |
| 1b (own split) | drop noisy conversion methods | none | 0.36 / 0.57, no real change, not kept |
| 2 (own split) | pitch track as vocoder input and model output | copy-synthesis (real mel into vocoder) loses HNR 11.4 -> 5.4 dB | 5.4 -> 5.8 |
| official split | retrained everything on the official split (T1/T2 never seen) | | HNR 1.5 dB (Alice) vs 8.8 real; voiced in 58% of frames vs 89% |
| 3 | extra 2048-point STFT loss (rewards harmonics) | | copy HNR 0.5 -> no gain |
| 4 | **harmonic oscillator bank, iSTFT branch off below 4 kHz in voiced frames** | vocoder makes aperiodic voicing | copy-synthesis HNR 0.5 -> 9.0 (real 8.4); Alice-voice output HNR 1.5 -> 10.9 (real 8.4); v3 top-1 0.30 -> 0.41 |
| 5 | 3500 more vocoder steps | | HNR 10.4, v3 0.42 / 0.65, ONNX re-exported (final) |
Not done in time: vocoder-in-the-loop STFT loss for the acoustic model (code exists, `--stft`, slow, one start was abandoned), fine-tuning the vocoder on predicted mels, GAN on the acoustic model.

## Final scores (final model = export/final2, official split; "n" = clips)
| set | n | MCD (dB, approx) | MR-STFT dist | critic v2 top-1 | top-3 | listener v3 top-1 | top-3 | mean p (v3) | length (s) |
|---|---|---|---|---|---|---|---|---|---|
| real take vs another real take (floor) | 26 | 30.3 | 2.24 | | | | | | |
| pair | 19 | 49.5 | 2.98 | 0.16 | 0.26 | 0.05 | 0.26 | 0.03 | 0.38 |
| take | 21 | 40.2 | 2.44 | 0.43 | 0.57 | 0.48 | 0.76 | 0.23 | 0.62 |
| pair_conv | 129 | 53.4 | 2.82 | 0.12 | 0.33 | 0.06 | 0.26 | 0.06 | 0.41 |
| take_conv | 16 | 56.5 | 3.14 | 0.44 | 0.56 | 0.38 | 0.75 | 0.29 | 0.63 |
| val_alice | 102 | 56.6 | 3.08 | 0.24 | 0.41 | 0.42 | 0.65 | 0.21 | 0.42 |
| val_emma | 102 | 60.6 | 3.86 | 0.09 | 0.23 | 0.19 | 0.30 | 0.10 | 0.47 |
| val_wh_p001 | 102 | 70.6 | 3.28 | 0.19 | 0.34 | 0.24 | 0.37 | 0.11 | 0.48 |
| val_rd_t001 | 102 | 57.9 | 3.36 | 0.18 | 0.31 | 0.24 | 0.44 | 0.11 | 0.40 |
| len0.6 | 47 |  |  | 0.19 | 0.32 | 0.32 | 0.60 | 0.17 | 0.33 |
| len1.0 | 47 |  |  | 0.26 | 0.45 | 0.43 | 0.66 | 0.23 | 0.54 |
| len1.5 | 47 |  |  | 0.21 | 0.55 | 0.45 | 0.66 | 0.22 | 0.80 |
| piper | 47 | 59.6 | 3.56 | 0.34 | 0.66 | 0.38 | 0.57 | 0.28 | 0.58 |
| real_pair | 19 |  |  | 1.00 | 1.00 | 0.53 | 0.63 | 0.46 | 0.42 |
| real_take | 21 |  |  | 1.00 | 1.00 | 1.00 | 1.00 | 0.97 | 0.65 |
| real_val | 102 |  |  | 0.73 | 0.88 | 0.29 | 0.50 | 0.20 | 0.46 |


Reading it: real T1 clips 0.29 / 0.50; tiny, Alice voice 0.42 / 0.65; Piper round 1 (47 sounds, a different set) 0.38 / 0.57. These three are within the noise of a weak listener (n=102, one standard error about 5 points), so **the listener cannot say the tiny model is better or worse than Piper or real**. The critic v2 says the opposite for the Alice voice (0.24 vs Piper 0.34), another sign the scores are not trustworthy. MCD to real is far from the take-to-take floor (57 vs 30).

### Noise (the owner's complaint 2) -- voiced sounds only, model minus its own real reference
| set | n | HNR dB: model | HNR dB: real ref | paired diff | noise floor dB (10th pct frame re peak): model | real | paired diff |
|---|---|---|---|---|---|---|---|
| take | 11 | 4.3 | -3.1 | +7.4 | -37.2 | -36.6 | -0.6 |
| pair | 10 | 4.9 | 0.3 | +4.6 | -31.5 | -32.7 | +1.2 |
| val_alice | 79 | 10.4 | 8.4 | +2.0 | -40.1 | -25.8 | -14.3 |
| val_emma | 79 | 16.2 | 8.4 | +7.7 | -69.0 | -25.8 | -43.2 |
| val_wh_p001 | 79 | 15.8 | 8.4 | +7.3 | -19.4 | -25.8 | +6.5 |
| val_rd_t001 | 79 | 2.8 | 8.4 | -5.7 | -39.1 | -25.8 | -13.3 |


HNR: Alice voice 10.4 dB vs real 8.4 (cleaner than real); emma voice 16.2; the teacher-style voice rd_t001 is worse than real (2.8 vs 8.4) because its real training clips are quiet and noisy. Deterministic, no sampling noise. The noise floor numbers are weak: real clips are cut tight, the model adds silence; a very low floor mostly means digital silence.

### Memorisation and generalisation tests
1. Held-out takes of seen (sound, voice) pairs ("take", 21 clips): listener v3 0.48 / 0.76; MCD 40.2 vs the take-to-take floor 30.3. It is not copying the training clips (it would be at the floor), but it is also not at the floor.
2. Lengths never trained (0.6x and 1.5x the sound's mean length): measured length follows the request (0.33 s, 0.54 s, 0.80 s for 0.6x, 1x, 1.5x), listener v3 top-1 0.32 / 0.43 / 0.45, no collapse; hold-stretch augmentation kept the edges.
3. **(sound, voice) pair never seen together: fails.** Real clips ("pair", n=19): listener v3 0.05 top-1 (real clips of the same: 0.53); converted pairs (n=129): 0.06. The sound identity does not transfer to a voice it was never trained with for that sound.

## Per-sound table (Alice voice vs the T1 real clip of the same sound; Piper round 1 on the same sound)
Per sound (listener p of the intended sound; MCD to real; length):

| sound | tiny p (val, Alice) | real val p | Piper r1 p | tiny MCD | Piper MCD | tiny len | real len | tiny HNR | real HNR | Piper HNR |
|---|---|---|---|---|---|---|---|---|---|---|
| long-e | 0.59 | 0.85 | 0.85 | 51.0 | 67.6 | 0.62 | 0.62 | 6.8 | 15.6 | 8.6 |
| long-oo | 0.13 | 0.01 | 0.05 | 66.8 | 64.2 | 0.61 | 0.62 | 22.0 | 19.8 | 19.5 |
| short-i | 0.12 | 0.01 | 0.17 | 57.7 | 51.1 | 0.40 | 0.39 | 11.0 | -4.0 | -8.2 |
| short-oo | 0.13 | 0.05 | 0.00 | 47.3 | 69.7 | 0.19 | 0.20 | 3.9 | 17.0 | 8.4 |
| schwa | 0.09 | 0.04 | 0.05 | 76.2 | 48.6 | 0.21 | 0.26 | -7.7 | -10.0 | 5.3 |
| short-e | 0.84 | 0.01 | 0.02 | 63.0 | 48.0 | 0.29 | 0.36 | -8.7 | -4.6 | -5.6 |
| r-er | 0.02 | 0.07 | 0.30 | 63.9 | 61.3 | 0.49 | 0.50 | 18.1 | 13.3 | 9.7 |
| short-u | 0.00 | 0.00 | 0.02 | 60.4 | 69.4 | 0.40 | 0.46 | 12.3 | -2.4 | -4.9 |
| aw-au | 0.33 | 0.01 | 0.47 | 66.6 | 69.0 | 0.54 | 0.55 | 14.4 | 13.4 | 18.6 |
| r-or | 0.40 | 0.06 | 0.20 | 79.7 | 67.6 | 0.50 | 0.50 | 16.3 | 12.4 | 7.4 |
| short-a | 0.14 | 0.00 | 0.66 | 67.2 | 53.2 | 0.35 | 0.39 | 10.0 | -2.5 | 7.8 |
| r-ar | 0.03 | 0.05 | 0.14 | 64.8 | 63.4 | 0.60 | 0.59 | 13.5 | 6.3 | 11.6 |
| short-o | 0.49 | 0.23 | 0.62 | 50.7 | 83.8 | 0.29 | 0.34 | 10.8 | -10.0 | 13.3 |
| cons-m | 0.05 | 0.04 | 0.01 | 55.6 | 62.1 | 0.44 | 0.45 | 21.4 | -6.1 | 8.6 |
| cons-n | 0.15 | 0.01 | 0.15 | 58.5 | 63.1 | 0.45 | 0.46 | 22.4 | -1.5 | 11.0 |
| digraph-ng | 0.46 | 0.06 | 0.04 | 56.7 | 64.4 | 0.46 | 0.49 | 19.7 | 20.9 | 15.9 |
| stop-b | 0.42 | 0.15 | 0.01 | 70.5 | 78.9 | 0.36 | 0.45 | -10.0 | -6.3 | 3.0 |
| stop-d | 0.01 | 0.01 | 0.01 | 71.2 | 71.2 | 0.46 | 0.49 | 6.3 | 1.0 | 5.4 |
| stop-g | 0.00 | 0.00 | 0.20 | 82.5 | 67.3 | 0.48 | 0.51 | -3.0 | -10.0 | -10.0 |
| cons-f | 0.03 | 0.06 | 0.04 | 37.7 | 42.9 | 0.46 | 0.42 |  | -3.9 | 2.6 |
| cons-v | 0.12 | 0.01 | 0.01 | 72.4 | 62.5 | 0.56 | 0.49 | 17.6 | -1.5 | 11.1 |
| digraph-th-quiet | 0.37 | 0.01 | 0.00 | 43.2 | 43.1 | 0.46 | 0.76 | -8.6 | -10.0 |  |
| digraph-th-voiced | 0.37 | 0.05 | 0.03 | 51.6 | 66.8 | 1.10 | 1.15 | 26.9 | 29.0 | -0.3 |
| cons-s | 0.47 | 0.20 | 0.48 | 45.2 | 79.2 | 0.46 | 0.48 | 5.4 | -10.0 | 6.7 |
| cons-z | 0.12 | 0.01 | 0.01 | 62.2 | 65.6 | 0.50 | 0.53 | 20.2 | 5.4 | 14.9 |
| digraph-sh | 0.86 | 0.98 | 0.77 | 31.2 | 44.1 | 0.75 | 0.77 | 8.9 |  | 6.7 |
| digraph-zh | 0.44 | 0.06 | 0.06 | 43.0 | 58.8 | 0.44 | 0.51 | 7.4 | -10.0 | 9.1 |
| cons-r | 0.11 | 0.12 | 0.04 | 54.9 | 68.8 | 0.48 | 0.47 | 22.2 | -1.3 | 14.6 |
| cons-y | 0.56 | 0.01 | 0.97 | 73.2 | 64.9 | 0.53 | 0.52 | 16.3 | 3.2 | 9.2 |
| cons-l | 0.07 | 0.00 | 0.07 | 47.8 | 60.6 | 0.27 | 0.49 | 5.6 | -6.4 | 12.1 |
| r-air | 0.09 | 0.04 | 0.15 | 70.9 | 91.4 | 0.54 | 0.49 | 8.0 | 1.4 | 9.2 |
| digraph-ch | 0.01 | 0.13 | 0.41 | 38.3 | 54.4 | 0.13 | 0.18 |  |  | 8.6 |
| r-ear | 0.06 | 0.90 | 0.10 | 59.1 | 63.3 | 0.45 | 0.48 | 14.8 | 10.6 | 7.5 |
| cons-h | 0.46 | 0.01 | 0.01 | 69.7 | 48.6 | 0.48 | 0.53 | 1.8 | -8.7 | 2.7 |
| stop-j | 0.03 | 0.02 | 0.73 | 48.1 | 41.1 | 0.54 | 0.58 | 15.2 | -10.0 | -0.3 |
| oi-oy | 0.14 | 0.81 | 0.83 | 60.5 | 58.6 | 0.46 | 0.47 | 11.7 | 8.4 | 6.5 |
| ow-ou | 0.26 | 0.59 | 0.61 | 49.9 | 49.4 | 0.41 | 0.43 | -0.0 | 12.6 | -6.6 |
| stop-p | 0.02 | 0.00 | 0.12 | 74.7 | 49.7 | 0.49 | 0.47 | -10.0 | -4.8 | 2.7 |
| stop-t | 0.01 | 0.00 | 0.06 | 54.8 | 65.7 | 0.37 | 0.50 | -10.0 | -2.3 | -10.0 |
| r-ure | 0.10 | 0.02 | 0.75 | 73.9 | 74.2 | 0.49 | 0.50 | 14.1 | 13.3 | 6.5 |
| extra-x | 0.29 | 0.08 | 0.65 | 49.5 | 48.2 | 0.47 | 0.48 | 4.3 | 1.3 | 3.8 |
| long-a | 0.29 | 0.49 | 0.72 | 48.4 | 42.1 | 0.58 | 0.58 | 15.2 | 15.7 | 1.3 |
| long-i | 0.41 | 0.89 | 0.88 | 56.4 | 47.0 | 0.58 | 0.61 | -8.1 | 5.4 | 10.3 |
| stop-ck | 0.02 | 0.01 | 0.01 | 58.6 | 40.7 | 0.46 | 0.54 | -10.0 | -5.7 | 5.3 |
| extra-qu | 0.16 | 0.00 | 0.02 | 50.2 | 35.9 | 0.47 | 0.45 | -9.9 | -10.0 | 1.8 |
| long-o | 0.05 | 0.06 | 0.63 | 67.3 | 60.4 | 0.64 | 0.62 | 7.9 | 15.7 | 3.9 |
| cons-w | 0.79 | 0.03 | 0.08 | 68.0 | 51.4 | 0.60 | 0.65 | 5.2 | -10.0 | 12.7 |

Worst 10 sounds (real val p minus tiny p, biggest first): r-ear (+0.84), oi-oy (+0.67), long-i (+0.48), ow-ou (+0.33), long-e (+0.26), long-a (+0.20), digraph-sh (+0.12), digraph-ch (+0.12), r-er (+0.05), cons-f (+0.03)

Worst 10 by listener gap: r-ear, oi-oy, long-i, ow-ou, long-e, long-a, digraph-sh, digraph-ch, r-er, cons-f. Pattern: diphthongs and long vowels (the sound moves, and the model gives a flat vowel), then ch and sh. Stop bursts are shorter and the real T1 stops are only 0.1-0.2 s long.

## Limits
- Sound identity is the main open gap (see memorisation test 3). 458 training clips are too few for the 47 x 14 grid; most voices are conversions of a few sources.
- No blend test: a 3-sound call runs and gives a wave of the right length, but nobody checked how it sounds.
- Listeners are weak; no human has heard anything. The owner must listen before any claim.
- Voice 2 on the page (emma) is the cleanest voice but has only 12 training clips, and its listener score is low (0.19).
- fp16 file: weights in half precision; sample differences up to 0.025 vs fp32.
- The vocoder was trained for about 30 k steps in total on a shared GPU; more steps should help.

## How to synthesize a sound from the ONNX (10 lines of Python)
```python
import json, numpy as np, onnxruntime as ort, soundfile as sf
meta = json.load(open("tiny_speaker_meta.json"))                       # sound ids, voice ids, method ids
sess = ort.InferenceSession("tiny_speaker_fp16.onnx", providers=["CPUExecutionProvider"])
def say(sounds, ms, voice="alice", method="seedvc"):                    # sounds: list of ids, ms: list of lengths in ms (one per sound)
    ids = np.array([[meta["sounds"].index(s) for s in sounds]], np.int64)
    frames = np.array([[1 + round(m / 1000 * 22050 / 256) for m in ms]], np.int64)
    return sess.run(None, {"sound_ids": ids, "frames": frames, "voice": np.array([meta["voices"].index(voice)], np.int64),
                           "method": np.array([meta["methods"].index(method)], np.int64)})[0][0]
sf.write("s.wav", say(["cons-s"], [700]), 22050)                        # the sound /s/, 0.7 s
sf.write("cat.wav", say(["stop-ck", "short-a", "stop-t"], [150, 300, 150]), 22050)   # a 3-sound call (blending quality not tested)
```
Needs `tiny_speaker_fp16.onnx` (or fp32) and `tiny_speaker_meta.json` from `export/final2/`. Voices: alice, bella, emma, george, heart, rd_r001, rd_t001, wh_g001, wh_n002, wh_p001, wh_w001, wh_w002, wh_w004, wh_w005. Method `none` = real-recording style, `seedvc` = converted-voice style (use it for alice, emma, bella, george, heart).

## Files
- Local: this folder: `common.py acoustic.py vocf0.py` (models), `prep.py prep_libri.py prep_f0_libri.py` (data), `train_voc.py train_voc_f0.py train_ac.py` (training), `evaluate.py report.py copysynth.py` (scoring), `export.py say_example.py build_listen.py`. `export/final2/` (ONNX, gitignored), `listen/index.html` (gitignored; 47 rows, real clip / Piper round 1 / tiny voice 1 (Alice) / tiny voice 2 (emma), loudness-normalised, 44 px buttons; real clips from website sources only), `report_final2.md` (all tables), `critic/` is on spark only.
- Spark `~/kamal/phonics-model/round2/speaker_tiny/`: `ck/` (every checkpoint: ac_r1, r2m, r4f0, r5; voc_pre, voc_ft, vocf0, vocf0h, vocf0s, vocH, vocH2, vocH3), `export/final` and `export/final2` (ONNX + meta + report), `out/<tag>/` (synthesized wavs and results.json per evaluation), `logs/`. **Disk used: 5.0 GB** (LibriTTS cache 2.6 GB, data cache 1.5 GB, checkpoints about 0.3 GB, out 0.4 GB). No audio or weights in git.

# Round 3 (started 2026-12-12 02:30; updated as it goes)
Goal from the coordinator: more data, moving sounds (diphthongs, long vowels), sh/ch/f, the unseen (sound, voice) pair test.

## Data (round 3)
- Added `round2/voices/manifest.jsonl`: 15 more voices (v01-v15), only `split=train` rows whose source is a train source in `splits.json` (1589 of 2452; the 863 test rows and all T1/T2-derived rows are never used).
- My filters on the new clips: HNR of a voiced sound fell more than 6 dB below its source (23 dropped); centre of gravity of f, s, sh, th, ch, j outside 0.8x-1.25x of the source's (109 dropped; round 2 showed Alice fricatives much brighter than real: sh 4876 vs 3798 Hz, f 5830 vs 3335, s 8413 vs 4937); length over 1.8 s (200 dropped, converted clips with long tails). **1004 of 1589 new clips survive.**
- Training set now **1461 clips (was 457), 29 voices, 7 to 50+ clips per sound (median 30)**.
- Unseen-pair test on purpose: for each of the 15 new voices 3 (sound, voice) pairs are removed from training entirely (1 glide sound + 2 other sounds): 45 pairs (test set `pair_v`). Same official held-out T1/T2 as before.
## Changes
1. Acoustic model: two-target glide. One sound id in; the model has a start embedding and an end embedding blended along the sound by a smooth ramp, plus progress features up to the 8th harmonic of the position. Plus a frame-to-frame (delta) mel loss so the spectrum has to move like the real clip.
2. Evaluation now also prints formant movement (F1, F2 at 20/50/80% of the sound) for vowels and glides, and centre of gravity and share of energy above 4 kHz for fricatives, next to real clips.
3. Vocoder fine-tuned again on the new training clips.
4. Variants tried after the first round-3 model (r3a): r3b = extra filter keeping converted s/sh/f only if their centre of gravity is within 0.7-1.4x of real clips; r3c = glide sounds sampled 2.5x and delta loss x3. Neither beat r3a, so r3a is the round-3 model.

## Round 3 results (official T1 real clips as reference; listener v3, because no exported listener v4 exists yet; v3 is weak: 29% top-1 on real unseen-speaker clips, so these are progress numbers, not proof of correct sounds)
Listener top-1 / top-3 of the intended sound:

| set | round 2 (final2) | round 3 (final3) | real |
|---|---|---|---|
| Alice-style voice, T1 val (n=102 clips) | 0.42 / 0.65 | 0.48 / 0.59 | 0.29 / 0.50 (T1 real) |
| memorised pairs ("take") | 0.48 / 0.76 | 0.57 / 0.67 | n/a |
| length 1.0x | 0.43 | 0.45 / 0.77 | n/a |
| unseen pair, real teacher T2 (n=19) | 0.05 | 0.11 / 0.26 | 0.53 / 0.63 |
| unseen pair, converted T2 copies | 0.06 / 0.27 | 0.12 / 0.34 | n/a |
| **unseen pair on purpose, 45 held-out (sound, voice) pairs, 76 clips** | 0.06 / 0.27 (round 2 never saw these voices, so only roughly comparable) | **0.22 / 0.59** | n/a |
| other voices val: v01 / v08 / v03 / emma / rd_t001 | n/a | 0.35 / 0.23 / 0.23 / 0.16 / 0.22 | |

Unseen-pair result: improved from a fail (0.05-0.06) to 0.22 top-1 / 0.59 top-3 on the 45 held-out pairs, still well under real (0.53). Real-teacher unseen pair is still weak (0.11). More voices and more clips per sound helped; it is not solved.

Other numbers: DTW MCD to real 40.7 on pair_v, 55.4 on val_alice (round 2: 57; floor take-vs-take 30.3). HNR of voiced sounds: Alice-style 10.0 dB vs real 8.4 (round 2: 10.4); v01 8.8, v08 9.3, v03 13.6, emma 15.9 (too clean), rd_t001 -0.2 (noisy teacher-style voice: still the weakest voice). Noise floor (10th percentile frame re peak) of the model is 12-44 dB below real, so the output is cleaner than real clips on that measure. Speaker output is deterministic.

Moving sounds (formant movement F2 at 20% to 80%, agreement with the one real T1 clip within 600 Hz, n=1 per cell so noisy): round 2 model 9 of 14 cells, round 3 first model 37 of 56. Variants r3b 38/56, r3c 35/56: no measurable difference. Matching real mostly: oi-oy, ow-ou, long-a, long-o, r-ear. Still not matching: long-i (Alice/v01 dF2 -60..-270 Hz vs real +1255), r-air, r-ure (wrong sign), aw-au, r-or (flat vs real +1140), long-e depends on voice. Honest status: the glide fix is inconclusive.

Fricatives (centre of gravity, Hz, Alice-style vs real): s 8225 vs 4937, f 5635 vs 3335, sh 4689 vs 3798 (v08 3632, v03 3188 are close), th-quiet 7044 vs 4862, ch 5155 vs 5027 (ok), j (stop-j) 657 vs 1919 (weak). Cause: the conversion training targets themselves are bright; filtering them (r3b) made sh collapse to ~2200 and did not fix s or f. Not fixed.

Worst sounds left (real minus tiny listener p): r-ear, long-i, long-e, oi-oy, long-a, stop-b, digraph-ch, digraph-sh, short-oo, r-ar.

## Round 3 files and sizes
`export/final3/`: tiny_speaker_fp32.onnx 9.42 MB, tiny_speaker_fp16.onnx 4.78 MB (weights fp16, cast back to fp32), 2.06 M params (acoustic 0.63 M, vocoder 1.43 M), real-time factor 0.010 (fp32) / 0.016 (fp16) on the spark CPU, ONNX vs torch max diff 4e-5 (fp32) / 0.026 (fp16). Both under the 10 MB goal. Listening page `listen/index.html` has columns: real, Round 1 Piper, Round 2 tiny, Round 3 tiny (Alice-style), Round 3 tiny (v01). Nobody has listened yet. spark folder 6.1 GB.
Limits: listener v4 not used (no exported model); sequences of sounds not tested for blend quality; fricative brightness and moving-sound identity remain open.

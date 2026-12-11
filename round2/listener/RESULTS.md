# Listener v3 results (round 2, Task B)

Date 2026-12-11. All data tier=research, internal only. **Nobody has listened to anything here.** Numbers come from small sets: read each one as a rough guide with the interval next to it, not as a measured accuracy.

## 1. Short answer

- The listener is a frozen speech encoder plus a small head: 47 sounds plus one extra class "not a clean sound" (letter names, added vowels, TTS errors). Output per clip: top-3, p(intended sound), verdict correct / not sure / wrong.
- **On speakers it never saw (T1: 102 real clips, 3 website speakers) top-1 is only 35% (95% interval 25 to 45) and top-3 53%; chance is 2%.** This is far from the old 80% goal. With about 200 real training clips and 5 real source families, identifying a sound from an unseen voice is hard.
- Verification, best model (hubert layer 5, real clips only): thresholds tuned on T1+T3 (optimistic, as asked): accepts **55% of correct clips (46 to 66) at 10% of wrong clips**, and **47% at 5%** (the 5% setting). With thresholds set honestly on out-of-fold data the wrong-accept rate on T3 came out 13% (target 10%) and 8% (target 5%), accept-correct 61% and 53%.
- **This is not good enough to tell a child "wrong".** It can only be a "confirm when it clearly heard the sound" helper, and it still lets through about 1 in 3 of the near-miss confusions (f/th, m/n, b/p ...). The Sound Garden bar (90% accept-correct at under 10% accept-wrong) is far away.
- **Does converted data help? Not clearly.** Same config for both arms, T1 top-1: real + converted minus real only = -5 points (hubert L5; interval -14 to 4) and -1 points (wavlm L5; -10 to 8). Accept-correct at 10% (honest): -9 (-17 to -1) and +9 (0 to 18). Every interval includes zero or favours real only. On the teacher's own held-out sounds (T2, 11 clips) converted data looks better, but 11 clips cannot carry a claim. Converted clips add voices, not pronunciations (vcreview said so); this agrees.

## 2. Data and split (the split file is `splits.json`; reuse it in later rounds)

- Rows come from `round2/data/manifest.jsonl` (315 real, 1088 converted) and `negatives.jsonl`. A converted clip belongs to the lineage of the real speaker its source came from. Whole lineages are held out with everything converted from them.
- **T1** = 102 real clips of 3 held-out website speakers (wh_r001 Read Naturally, wh_j001 jbdowse, wh_g002 SoundScript; all 47 sounds). The 54 converted clips made from those speakers' clips (round 1) are excluded from training.
- **T2** = all 11 real teacher takes of 5 sounds (stop-d, cons-f, cons-m, short-i, stop-ck) plus all 125 clips converted from them (T2conv). The teacher's other 18 sounds and the reference-course clips stay in training.
- **T3** = held-out half of the negatives by intended sound: 84 letter-name and 18 added-vowel clips (untuned Piper), 12 Jugnu clips, plus 54 near-miss rows made from real T1/T2 clips (a real f presented as th and so on). 168 wrong clips in total.
- Training: 202 real clips, 909 converted, 73 negatives (before augmentation). Validation negatives (40) and near-miss rows of training speakers (77) are used only to set thresholds. Cross-validation: 4 folds by lineage (reference course, PolyU, teacher, all small website speakers).
- Not done: the voice hold-out is by lineage (real speaker); the 5 target voices (alice, emma, heart, bella, george) all appear in training. Holding out a converted voice was not run.
- The second builder's extra converted voices (`round2/voices/manifest.jsonl`) did not exist when I trained, so they are **not included**. Retrain when it lands: `cd ~/kamal/phonics-model/round2/listener; export HF_HOME=$PWD/hf_home PYTHONPATH=$PWD/pylib EXTRA_MANIFEST=~/kamal/phonics-model/round2/voices/manifest.jsonl; python make_tables.py aug; for e in wavlm wav2vec2 hubert; do python make_tables.py embed $e; python run_listener.py $e; done; python final_eval.py` (only its `split=train` rows enter; rows from T1/T2 lineages are excluded; this path is written but was not run).

## 3. Model and training

- Encoders tried (frozen): WavLM-base-plus, wav2vec2-base, HuBERT-base-ls960. Features: mean and std over time of one hidden layer (layers 3, 5, 7, 9, 11). Heads: logistic regression or a 512-unit MLP. 30 configs per arm, chosen by cross-validation (accept-correct at 10% accept-wrong on out-of-fold data, then top-1), never on T1/T2/T3. Ensemble of 3 head seeds.
- Augmentation (made once, 4 copies per training clip, 16 per real clip; every copy a random mix): pitch shift -4 to +6 semitones; child-like voice change (pitch and formants moved together, factor 0.8 to 1.4, sometimes formants only); tempo 0.9 to 1.1; synthetic room reverb; coloured room noise 10 to 35 dB; phone-microphone band limits (300-3400 Hz, 4 kHz low-pass, 120-6000 Hz) with optional saturation; hard clipping; level -20 to +6 dB; 30% of copies NOT trimmed, with up to 0.6 s of silence before (late start) and 0.5 s after.
- Light fine-tuning of the top encoder layers was **not run** (time; with 200 real clips the gain would be uncertain). Only frozen encoders plus head were tested.

## 4. Ablation: does converted data help? (same test sets)

Three arms: **real only** (real clips + negatives), **real + converted**, and a control **real only with as many augmented rows as real + converted** (is it the data or just more rows?). 'sel' = config chosen per arm by cross-validation; the two 'fixed' blocks use one config for all arms (cleaner comparison).

**Per-arm selected config (chosen on cross-validation)**

| arm | config | T1 top-1 | T1 top-3 | T2 top-1 (11) | T2conv top-1 | accept-correct @10% honest | accept-wrong @10% honest | accept-correct @5% honest | accept-wrong @5% honest |
|---|---|---|---|---|---|---|---|---|---|
| real_only | hubert L5 mlp | 35% (25 to 45) | 53% | 9% (0 to 27) | 9% | 61% (52 to 71) | 13% (8 to 18) | 53% (43 to 64) | 8% (4 to 12) |
| real_conv | wavlm L5 mlp | 29% (21 to 38) | 50% | 18% (0 to 45) | 6% | 59% (49 to 68) | 18% (13 to 24) | 42% (32 to 52) | 8% (5 to 13) |
| real_aug_ctrl | wav2vec2 L3 mlp | 27% (20 to 35) | 53% | 9% (0 to 27) | 22% | 63% (53 to 72) | 12% (8 to 18) | 49% (39 to 59) | 8% (4 to 12) |

Thresholds tuned on T1+T3 themselves (optimistic, because the same clips set and test the threshold): accept-correct (accept-wrong)

| arm | @10% | @5% |
|---|---|---|
| real_only | 55% (10%) | 47% (5%) |
| real_conv | 42% (10%) | 23% (5%) |
| real_aug_ctrl | 54% (10%) | 25% (5%) |

**Fixed config hubert 5 mlp for all arms**

| arm | config | T1 top-1 | T1 top-3 | T2 top-1 (11) | T2conv top-1 | accept-correct @10% honest | accept-wrong @10% honest | accept-correct @5% honest | accept-wrong @5% honest |
|---|---|---|---|---|---|---|---|---|---|
| real_only | hubert L5 mlp | 35% (25 to 45) | 53% | 9% (0 to 27) | 9% | 61% (52 to 71) | 13% (8 to 18) | 53% (43 to 64) | 8% (4 to 12) |
| real_conv | hubert L5 mlp | 30% (22 to 39) | 55% | 27% (0 to 55) | 12% | 52% (42 to 62) | 9% (5 to 13) | 46% (37 to 56) | 7% (3 to 11) |
| real_aug_ctrl | hubert L5 mlp | 35% (26 to 45) | 54% | 0% (0 to 0) | 19% | 49% (40 to 59) | 7% (4 to 11) | 41% (31 to 51) | 4% (1 to 7) |

Thresholds tuned on T1+T3 themselves (optimistic, because the same clips set and test the threshold): accept-correct (accept-wrong)

| arm | @10% | @5% |
|---|---|---|
| real_only | 55% (10%) | 47% (5%) |
| real_conv | 56% (10%) | 33% (5%) |
| real_aug_ctrl | 53% (10%) | 48% (5%) |

Paired bootstrap on T1, real + converted minus real only: top1 -4.9 points (-14 to 4); ac10_honest -8.8 points (-17 to -1); ac5_honest -6.9 points (-15 to 1).

**Fixed config wavlm 5 mlp for all arms**

| arm | config | T1 top-1 | T1 top-3 | T2 top-1 (11) | T2conv top-1 | accept-correct @10% honest | accept-wrong @10% honest | accept-correct @5% honest | accept-wrong @5% honest |
|---|---|---|---|---|---|---|---|---|---|
| real_only | wavlm L5 mlp | 30% (22 to 40) | 48% | 0% (0 to 0) | 9% | 50% (41 to 60) | 12% (7 to 17) | 40% (31 to 49) | 7% (3 to 11) |
| real_conv | wavlm L5 mlp | 29% (21 to 38) | 50% | 18% (0 to 45) | 6% | 59% (49 to 68) | 18% (13 to 24) | 42% (32 to 52) | 8% (5 to 13) |
| real_aug_ctrl | wavlm L5 mlp | 34% (25 to 44) | 46% | 9% (0 to 27) | 14% | 51% (42 to 61) | 10% (6 to 15) | 41% (31 to 51) | 8% (5 to 13) |

Thresholds tuned on T1+T3 themselves (optimistic, because the same clips set and test the threshold): accept-correct (accept-wrong)

| arm | @10% | @5% |
|---|---|---|
| real_only | 46% (10%) | 34% (5%) |
| real_conv | 42% (10%) | 23% (5%) |
| real_aug_ctrl | 50% (10%) | 31% (5%) |

Paired bootstrap on T1, real + converted minus real only: top1 -1.0 points (-10 to 8); ac10_honest +8.8 points (0 to 18); ac5_honest +2.0 points (-6 to 10).

Reading: intervals are wide (102 correct clips, 168 wrong clips, 11 teacher takes); the arms are not separable on T1. The cross-validation picks a different encoder for every arm, so the 'sel' table also mixes data and config; use the fixed blocks for the data question. The "not a clean sound" class is trained from the same negatives in all arms. Converted clips did not raise top-1 on unseen speakers.

## 5. Best model, errors, thresholds

- **Exported model: `model_best.pt` = real-only arm, hubert layer 5, MLP head**, chosen as best on cross-validation (out-of-fold accept-correct 56% at 10%, top-1 21%), not on the test sets. It is the same model as the 'real_only' row of the first table. Size: heads 9.4 MB; the HuBERT encoder cut to 5 layers is about 45 M parameters (about 180 MB fp32). The small on-device version is section 7.
- Verdict rule: **correct** if p(intended) is above t (t from out-of-fold data: at most 10 or 5% of wrong clips accepted); **wrong** if p(intended) is below the value that 5% of correct out-of-fold clips fall under; else **not sure**. On T1 (honest 10% thresholds) 32% of correct clips were not sure and 7% were called wrong.
- Accept-wrong by type at the honest 10% threshold: added_vowel 6%, jugnu_known_wrong 33%, letter_name 0%, near_miss 31%. Jugnu and near-miss are the weak spots (the Jugnu set has 12 clips here; 6 of the 23 might be fine).
- Worst confusions on T1+T2 (true sound -> heard as, count): cons-y -> long-e (2); long-oo -> short-oo (2); stop-ck -> stop-t (2); stop-d -> stop-g (2); cons-m -> cons-n (2); long-oo -> r-or (1); short-oo -> r-or (1); short-u -> r-ar (1); r-or -> aw-au (1); short-a -> r-er (1).
- Sounds never right on T1 (18 of 47, 2 clips each): cons-w, cons-y, digraph-ng, digraph-th-quiet, digraph-th-voiced, digraph-zh, extra-qu, long-a, long-o, long-oo, r-air, r-or, r-ure, short-o, short-oo, short-u, stop-ck, stop-p. Long and short oo, short u/o, th, zh and r-vowels are the weakest, as in round 1's judge.

## 6. Using it

- Script: `python score.py --clips <dir or manifest.jsonl> [--intended SID] [--level 10|5] [--out scores.jsonl]` (run with `PYTHONPATH=pylib`, `HF_HOME=hf_home` on spark). Output per clip: top-3, p(intended), p(not a clean sound), verdict.
- **Frozen loss for speaker training:** `scorer.py`, `ListenerScorer(nn.Module)`; load with `from scorer import load_scorer; m = load_scorer('model_best.pt', hf_home='.../hf_home').cuda().eval()`. Input: float waveform [B, T], 16 kHz mono, any gain (normalised inside), 0.3 to 2 s, equal lengths in a batch (zero padding changes results by up to 0.17 in probability because the encoder's first group-norm sees the padding); trim the leading/trailing silence of generated audio first (not differentiable). Output: log-probabilities [B, 48] (47 sounds in `sids.json` order, class 47 = not a clean sound). Parameters are frozen; gradients flow to the waveform (checked). Loss example: `-m(wave)[torch.arange(B), k].mean()`. Parity with the cached features checked on 8 clips (max difference 0.0003). Speaker note: the listener is weak (see above); use it as a progress meter and a veto on obvious errors, not as the only judge.
- Row-level outputs and probabilities for every arm are on spark (`probs_*.npz`, `model_*.pt`).

## 7. Tiny on-device listener (distillation)

Small CNN (depthwise-separable, 4 stages) on a 64-band log-mel front end computed inside the model from a 16 kHz waveform (up to 2 s); trained on the same rows as the real + converted arm, with the big real-only model's soft outputs (temperature 2) as extra targets (`distill`), or hard labels only (`hard`). Same sets, same honest thresholds (4-fold out-of-fold calibration).

| model | params | ONNX size | CPU ms per 2 s clip (1 thread) | T1 top-1 | T1 top-3 | T2 top-1 | accept-correct @10% honest (accept-wrong) | accept-correct @5% honest (accept-wrong) | accept-correct @10% tuned |
|---|---|---|---|---|---|---|---|---|---|
| big (hubert L5 + MLP) | ~45 M + head | ~180 MB | not measured | 35% | 53% | 9% | 61% (13%) | 53% (8%) | 55% |
| tiny distill | 51 k | 0.91 MB | 0.9 | 35% | 52% | 18% | 46% (11%) | 39% (7%) | 46% |
| tiny hard | 51 k | 0.91 MB | 0.9 | 32% | 53% | 27% | 43% (11%) | 32% (4%) | 43% |

**Cost of going tiny:** top-1 on T1 is the same as the big model within noise (35% vs 35% for the distilled one); accept-correct at 10% honest drops by about 15 points (61% to 46%) and at 5% by about 14 (53% to 39%), at similar accept-wrong (11% and 7%). Distillation versus hard labels: distilled is better on T1 verification (46% vs 43% at 10%, 39% vs 32% at 5%), hard labels better on T2 top-1 (27% vs 18%, 11 clips): both differences are inside the noise. The model is 0.9 MB (51 k parameters, of which about 0.65 MB in the log-mel kernels).

Files: `tiny/` (scripts, results json), ONNX in `export/tiny_<tag>.onnx` (input `wave` [1, T] float32 16 kHz, output `logprobs` [1, 48]), usage in `tiny/example.py` (10 lines, onnxruntime + librosa, thresholds in `tiny/onnx_<tag>.json`). The log-mel is inside the ONNX graph. Not tested on a phone or in a browser; speed is spark CPU, one thread (the box was busy, so timings are rough). The big model's soft outputs on its own training rows are slightly overconfident; the converted rows were never seen by that model, so they are honest soft targets.

## 8. Limits (all of them)

- Nobody has listened to anything. Labels of the negatives are by construction (text, set membership), not by ear; the Piper text may be read in unexpected ways by espeak.
- Only adult voices. Converted "child-like" voices (af_bella, pitch/formant augmentation) are not children; no real child has been tested. Do not read any number as a child result.
- Real training data is tiny: 202 real clips from 5 source families for 47 sounds (some sounds 2 clips). Test sets are small (102 / 11 / 168 clips); 95% intervals are about +-10 points on T1 and far wider on T2.
- Thresholds are tuned on small sets. The honest (out-of-fold) thresholds missed the 10% target on T3 (see table); the 'tuned on T1+T3' numbers hit it only because they were set on the test clips themselves.
- Accept-wrong is pooled over four negative types with different counts; the near-miss part (real clip of the confusable sound) is the hardest and dominates the failures.
- The T1 speakers come from websites; the held-out voice is a real voice, but the recording chain (clean studio-like mp3) is closer to training than a phone microphone is. Robustness to phone microphones was only trained with augmentation, not measured on real phone recordings.
- Config selection used 4 lineage folds of the same small data; the three encoders and layers differ by less than the noise.
- Converted voices are all in the training set; a held-out converted voice was not tested. The second builder's voices are not included (retrain command in section 2).
- Fine-tuning of encoder layers was not run. Audio from the reference course is in the training set of these internal models (internal only, never shipped).

# Speaker round 8: a sharper acoustic model, trained with the vocoder

**Nobody has listened to any round 8 clip.** Every number below is a MACHINE score. "v6" = the frozen big listener (`round2/listener_v6/export/listener_v6.pt`, verifier threshold = 10% of wrong clips pass); "ok" = the verifier accepts the clip; "top-1" = the listener names the intended sound. "meter" = the round 6 robotic meter (relative only: real clips 0.40-0.47; it was fitted on 188 of the owner's ear ticks and cannot tell real from synthetic). Mel ratios are model mel / real-target mel. The owner's ear is the only judge of "robotic"; page: `listen/index.html` (saves `speaker_r8_review_<date>.json` into `round2/reviews/`).
Spark: `~/kamal/phonics-model/round2/speaker_r8/` (audio, checkpoints, logs stay there). Scripts: `scripts/`. Tables: `res/`.

## 0. Corrections and plain summary

- **The vocoder is NOT solved either.** The round 7 note "p352 keeps real clips" came from the weak tiny listener v5. By the big v6 listener p352 barely beats the old vocoder on real clips (section 1: ok 0.26 / 0.50 against 0.17 / 0.43; real clips 0.83 / 0.89).
- **The mel blur was real and the GAN fixes it on the numbers** (roughness 0.43 -> 0.83-1.15), but a sharper mel alone did not move the big listener (candidates a, b).
- **Training the acoustic model and the vocoder together (candidate c) is the only change that moved the big listener**: verifier-ok 0.16 -> 0.24 (5 voices, 235 clips, standard error 0.03), robotic meter 0.63 -> 0.53, fricative high band restored. It is still far below real clips (0.83-0.89), and sounds g, zh, ng, v, l, quiet th are still heard as other sounds.
- **The public-safe version (p, no ReadingCraft, no teacher, no Kaggle audio) gets about half of that gain** (ok 0.17), but its vocoder is much better on clips it never saw (section 4).
- **Best vocoder lead:** BigVGAN base fine-tuned on our isolated sounds, only 1000 steps so far: copy-synthesis ok 0.48 (teacher) / 0.78 (ReadingCraft) on clips it never saw, against 0.26 / 0.50 for p352 (section 7). It is not behind an acoustic model, not exported, not timed.
- Nothing here says the output sounds less robotic. That needs the owner's ear.

## 1. Job 1: round 5 and round 7 on the big listener, 47 sounds, plus copy-synthesis (`res/s6_*.jsonl`)

Voice alice, method seedvc, r5 lengths, gate -8.5, no jitter (as shipped).

| row | what | v6 top-1 | v6 ok | stops top-1 | meter |
|---|---|---|---|---|---|
| a5_tiny (= t5) | r5 as shipped (r5 acoustic + old 1.4 M vocoder) | 0.40 | 0.19 | 4/8 | 0.47 |
| a5_p352 | round 7 (r5 acoustic + p352 13 MB student vocoder) | 0.34 | 0.28 | 5/8 | 0.67 |

One clip per sound: standard error about 0.07, so these two are not separable on top-1. Copy-synthesis (real clip -> its mel + F0 -> vocoder), same listener:

| clips | real | old vocoder | p352 | c_joint vocoder (INTERNAL, saw these clips) | p_joint vocoder (public-safe, never saw them) |
|---|---|---|---|---|---|
| human teacher (n=23) top-1 / ok | 0.70 / 0.83 | 0.57 / 0.17 | 0.52 / 0.26 | 0.70 / 0.48 | 0.61 / 0.30 |
| ReadingCraft (n=46) | 0.65 / 0.89 | 0.57 / 0.43 | 0.63 / 0.50 | 0.70 / 0.70 | 0.65 / 0.65 |
| Kaggle phoneme set (n=37, held out of c and p) | 0.59 / 0.36 | | 0.36 / 0.05 | 0.33 / 0.13 | 0.41 / 0.14 |

Reading it: p352 is only a little better than the old vocoder on real clips. The jointly trained vocoders gain on clips of the same kind (ReadingCraft 0.50 -> 0.65-0.70). The public-safe one has never seen ReadingCraft or teacher clips and still gets 0.65 on ReadingCraft, so that gain is not memorisation of those clips. On the held-out Kaggle clips it only moves 0.05 -> 0.13-0.14 (real 0.36). The Kaggle clips are narrow band (see section 5), which the listener punishes even when untouched.

## 2. Candidates (job 2). 5 voices (alice, bella, emma, george, heart) x 47 sounds = 235 clips per row, jitter 20 cents (r6 recipe), standard error about 0.03

Baseline "r5c" = round 5 acoustic model `ac_v5c` (the warm start of every candidate). "old" = round 5 vocoder, "p352" = round 7 student.

| row | acoustic | vocoder | v6 top-1 | v6 ok | stops top-1 | meter | mel time-var / roughness (alice) |
|---|---|---|---|---|---|---|---|
| a5c_tiny | r5c | old | 0.25 | 0.08 | 0.33 | 0.45 | 0.79 / 0.43 |
| a5c_p352 | r5c | p352 | 0.28 | 0.16 | 0.42 | 0.63 | 0.79 / 0.43 |
| a_mgan_tiny | a: r5c + mel GAN, 4000 steps | old | 0.27 | 0.10 | 0.28 | 0.47 | 0.90 / 0.83 |
| a_mgan_p352 | a | p352 | 0.25 | 0.13 | 0.38 | 0.63 | 0.90 / 0.83 |
| b_big_tiny | b: 4.8 M acoustic (D 256, 12 blocks) + mel GAN, from scratch, 8000 steps | old | 0.26 | 0.07 | 0.40 | 0.49 | 0.97 / 0.90 |
| b_big_p352 | b | p352 | 0.31 | 0.14 | 0.40 | 0.65 | 0.97 / 0.90 |
| c_s2000 | c: joint (a + p352, waveform losses + BigVGAN MPD/CQT discriminators), step 2000 | its own | 0.30 | 0.23 | 0.28 | 0.54 | 0.85 / 0.80 |
| c_s4000 | step 4000 | its own | 0.33 | 0.24 | 0.30 | 0.54 | |
| c_s6000 | step 6000 | its own | 0.31 | 0.24 | 0.25 | 0.51 | |
| **c_final (INTERNAL ONLY)** | step 8000 | its own | 0.32 | **0.24** | 0.28 | **0.53** | 0.91 / 1.10 |
| **p_final (public-safe)** | p: same recipe, public clips only, acoustic from scratch (3000 acoustic-only steps, then 6000 joint) | its own | 0.29 | **0.17** | 0.30 | 0.58 | 0.94 / 1.15 |

- Mel time-variance 0.79 -> 0.9+ and roughness 0.43 -> 0.8-1.15 against the real training targets: **the flat-mel measurement is fixed** by the GAN loss (a, b, c, p). That did not move v6 by itself (a, b within noise of r5c).
- b (bigger acoustic model, 7.6x the parameters) was no better than a on any listener number; the 0.62 M acoustic model is not the limit.
- c is the only row whose v6 ok (0.23-0.24) is clearly above r5c + p352 (0.16) and r5 (0.08), 2-3 standard errors. It plateaued after 2000-4000 steps. Half-budget check: c was already at 0.23 at step 2000, so no early stop was needed.
- c's warm start is `ac_v5c`, trained on ReadingCraft and teacher clips (and their voice-converted copies), so **c_final is INTERNAL ONLY**.
- Stops: stop top-1 (8 clips x 5 voices = 40) did not improve (0.25-0.42, noise about 0.08).
- Per sound, 47 clips, alice voice (top: p(intended) / verifier-ok / what the listener hears), only sounds the owner marked wrong in round 4 (`res`, `persound8.py`):
  - **Fixed or improved**: stop-ck (r5 0.08 -> c 0.63 ok, p 0.06), stop-b (0.48 -> c 0.74 ok; p 0.01), extra-qu (0.03 -> 0.50-0.52), digraph-ch (0.45 -> c 0.58 ok; p 0.15), cons-z (0.01 -> p 0.30; c 0.09), cons-n (0.11 -> p 0.67).
  - **Still wrong in every row**: stop-g (0.00-0.01), digraph-zh (0.00-0.03), digraph-ng (0.01-0.17), cons-v (0.01-0.09), cons-l (0.02-0.09), digraph-th-quiet (0.09-0.13, heard as f), short-oo, long-oo.
  - sh is already recognised (0.72-0.83) but never "ok".

## 3. What the loss weights were

Acoustic loss = mel L1 (edge and stop weighting as r5/r6) + delta loss + F0 and voiced loss. a/b add a multi-scale patch mel discriminator (spectral-norm 2-D conv, full-res and 2x pooled, windows of 16 frames, LS-GAN + feature matching, weight 1 / 2). c/p: acoustic loss x 20 + waveform losses (45 x mel L1, 5 x multi-resolution STFT, LS-GAN + 6 x feature matching with BigVGAN v2's pretrained MPD and CQT discriminators, adapted ones from p352), pitch jitter 20 cents on the F0 fed to the vocoder (like synthesis), 30% of items feed the vocoder the TRUE mel and F0 ("anchor", keeps copy-synthesis fidelity). Batch 16, acoustic lr 3e-4 (p: 1e-3 for the first 3000 acoustic-only steps), vocoder lr 5e-5, discriminator lr 5e-5, cosine, 8000 steps (p: 9000). `scripts/train_ac8.py`. Resumable, checkpoints every 500 steps.

## 4. Datasets actually used in training (clip counts)

Acoustic model and joint training (items = real recordings + voice-converted copies of them, `items8`, split train):

| dataset (collection) | real | converted | c_final | p_final |
|---|---|---|---|---|
| ReadingCraft (internal reference course audio) | 46 | 439 | yes | NO |
| human teacher takes | 14 | 152 | yes | NO |
| Chaski phoneme project (CC BY 4.0) | 272 | 0 | yes | yes |
| web: gh_letter_sounds | 17 | 169 | yes | yes |
| web: newcastle | 12 | 89 | yes | yes |
| web: polyu | 41 | 233 | yes | yes |
| web: wikimedia | 23 | 184 | yes | yes |
| **total** | 425 real + 1266 converted = **1691** | | 1691 | **1040** (365 real + 675 converted) |

Plus, for every row above: the r5 acoustic model `ac_v5c` (c_final: warm start; it saw all of the first block; p_final: NOT used, trained from scratch), the vocoder p352 (init: pruned `speechbrain/tts-hifigan-libritts-22050Hz`, Apache-2.0, LibriTTS; round 7 trained it on LibriTTS dev-clean 3.0 h CC BY 4.0 + 392 own clips of the public kind: web, Chaski, model outputs), and BigVGAN v2's pretrained MPD + CQT discriminators (MIT, training mix not audited). Web collections are "research tier" like everything in this project: their licences were not audited here, so "public-safe" below means only "no ReadingCraft, no teacher audio, no Kaggle".
Not in c_final / p_final: the Kaggle "phoneme sound collection" (37 clips used after dropping duplicates; see sections 5-6): used only as test and reference, and in the two follow-up runs marked below.

## 5. High-band energy (the listener builder's finding: v6 reacts to bandwidth). CPU, `scripts/hiband8.py`, `res/hiband.md`

Share of spectral power above 3 kHz / above 6 kHz, median per clip, active frames, by class.

| set | fricatives (f s sh th h) | voiced fricatives (v z th zh) | stops + ch | nasals/liquids/glides | vowels | all |
|---|---|---|---|---|---|---|
| real human (teacher) | 55.5 / 50.9 (n=3) | 0.8 / 0.6 (n=1) | 1.6 / 0.9 | 0.2 / 0.0 | 1.3 / 0.1 | 1.0 / 0.1 |
| real ReadingCraft | 74.1 / 53.6 (n=5) | 3.5 / 1.7 (n=4) | 7.2 / 1.5 | 0.0 / 0.0 | 0.7 / 0.0 | 0.7 / 0.0 |
| same clips, old vocoder (human / RC) | 55.8 / 52.3 ; 72.4 / 53.2 | 1.1 / 0.9 ; 2.6 / 1.2 | 2.0 / 1.0 ; 8.0 / 1.8 | | | 1.2 / 0.1 ; 1.1 / 0.0 |
| same, p352 (human / RC) | 67.9 / 61.5 ; 73.2 / **43.0** | 3.9 / 2.9 ; 5.2 / 2.5 | 1.7 / 0.8 ; 8.3 / 1.6 | | | 2.1 / 0.1 ; 1.0 / 0.0 |
| same, c_joint vocoder (human / RC) | 56.7 / 51.2 ; 71.1 / **46.5** | 0.8 / 0.6 ; 4.9 / 2.1 | 1.3 / 0.6 ; 8.1 / 1.5 | | | 1.0 / 0.1 ; 0.9 / 0.0 |
| same, p_joint vocoder (RC) | 74.4 / **44.9** | 4.4 / 1.5 | 7.9 / 1.1 | 0.0 / 0.0 | 0.8 / 0.0 | 1.0 / 0.0 |
| r5 output (t5) | 74.0 / **40.6** | 0.7 / 0.2 | 8.1 / 1.8 | 0.1 / 0.1 | 0.3 / 0.1 | 1.0 / 0.3 |
| r7 output (r5 acoustic + p352) | 71.2 / **39.3** | 3.0 / 1.2 | 12.5 / 3.1 | 0.7 / 0.3 | 1.0 / 0.3 | 2.8 / 0.7 |
| c_final output | 81.3 / **50.0** | 1.7 / 0.4 | 9.6 / 3.4 | 1.0 / 0.7 | 1.1 / 0.5 | 2.8 / 0.7 |
| p_final output | 75.3 / **32.3** | 2.2 / 0.4 | 21.3 / 5.1 | 2.6 / 0.8 | 1.1 / 0.5 | 2.6 / 0.7 |
| Kaggle phoneme clips (real) | 1.2 / 0.2 | 0.3 / 0.1 | 0.8 / 0.0 | 0.7 / 0.0 | 0.7 / 0.0 | 0.8 / 0.0 |

Reading it (n is 1-5 clips per fricative cell: a weak table): (1) the old vocoder keeps the high band on real clips; the student vocoders lose some of the fricative top above 6 kHz (53.6 -> 43-47% on ReadingCraft). (2) The acoustic models are short on fricative top too: r5 and r7 outputs 39-41% above 6 kHz against 51-54% in real clips; c_final gets 50%, p_final only 32% and puts too much into stops (21% above 3 kHz against 7-8% real). (3) Voiced fricatives (v z zh, th) have almost nothing above 6 kHz in the r5 output (0.2%) against 1.7% in real ReadingCraft, and are the sounds still wrong. (4) The Kaggle clips are narrow band (0.8% above 3 kHz overall; fricatives 1.2%), so they score low in v6 untouched (0.36). This is a concrete, fixable target (high-band loss weight, multi-band discriminator, fmax) and a better progress meter than verifier-ok alone; **not tried in round 8**.

## 6. Kaggle phoneme collection (owner heard: real human, correct; GPL-3.0 on Kaggle, origin unknown)

37 clips used (39 mapped; EY duplicates EH and ZH duplicates Z audio so they were dropped; A, A-AH skipped as unclear, OW.wav used, UR duplicates ER). One voice, narrow band, 0.45-2.0 s. Used as: copy-synthesis test set (section 1, held out), extra reference row on the listening page (every sound that has one), and in the two follow-up runs (section 7). **Any model trained on them is INTERNAL UNTIL THE LICENCE IS CHECKED**; c_final and p_final never saw them. They enter training under the existing voice label "chaski" (the voice vocabulary is fixed).

## 7. Follow-up runs started with the second slot (status at the end of this note: see below)

- `bb_kaggle` (INTERNAL, uses Kaggle clips): BigVGAN base (14 M parameters, MIT; 28 MB fp16, about 14 MB int8) fine-tuned as the vocoder (input 80 mel + 2 pitch channels, other layers pretrained, MPD/CQT discriminators, blur augmentation 0.5, bs 8, lr 1e-4). This is the "accept about 14 MB" test: r7 measured the untouched BigVGAN base at 0.74 / 0.87 on real clips. It runs at 3.8 s/step on the busy shared GPU (other jobs running), so only a part of the planned 6000 steps could be afforded.
- `c2_kaggle` (INTERNAL): c_final continued for 3000 steps with the Kaggle clips added.
**Result of `bb_kaggle` at step 1000 of the planned 6000 (stopped there: the shared spark got a heavy job from another team, so I dropped back to one run and did not spend more).** Copy-synthesis, v6 top-1 / ok (machine): human teacher clips 0.65 / **0.48**, ReadingCraft 0.70 / **0.78** (neither collection was in its training data; real 0.83 / 0.89), Kaggle clips 0.57 / 0.16 (they WERE in its training, so this row is inflated; real 0.36). Compare the public-safe jointly trained vocoder p_joint: 0.30 and 0.65, and p352: 0.26 and 0.50. So after 1000 steps the fine-tuned BigVGAN base is the best vocoder measured in round 8 on clips it never saw, 14 M parameters (28 MB fp16, about 14 MB int8). It has NOT been put behind an acoustic model, not exported (BigVGAN with snake activations may not export to ONNX cleanly; r7 could not export v2) and not timed on CPU. Checkpoint `ck/bb_s1000.pt` (spark only). It used the Kaggle clips, so it is INTERNAL until the licence is checked; the same run without them is the public version of this test.
- `c2_kaggle` (c_final continued with the Kaggle clips) was started and stopped after about 100 steps when the machine got loaded; no result.

## 8. Export (job 4)

`round2/speaker_tiny/export/final8/` = **c_final, INTERNAL ONLY**; `final8_public/` = p_final (public-safe data). Each: `tiny_speaker_fp16.onnx` 14.7 MB, `tiny_speaker_q8.onnx` 8.1 MB (int8 conv weights), `say_example.py`, `tiny_speaker_meta.json`, `natural_lengths.json`, `export_report.json`. The graph contains the acoustic model (0.63 M), the 13 MB student vocoder (6.65 M parameters), the fixed pitch-jitter table (seed 1234, 20 cents, r6 recipe) and the output gate -8.5; r4 stop gate, r5 lengths, r6 jitter are kept. CPU speed 1 thread on the shared spark CPU: real-time factor 0.24 (fp16), 0.22 (q8) - 3x slower than round 5's 0.067 and not measured on a phone. ONNX vs PyTorch max abs difference: fp32 8e-5, fp16 0.006, **q8 0.094** (waveform range +-1; the int8 file is audibly different from fp16 until someone listens: not checked). Licences: init of the vocoder is Apache-2.0 (speechbrain LibriTTS HiFi-GAN), discriminators MIT (BigVGAN v2, training mix not audited), data as in section 4. The ReadingCraft/teacher warm start makes `final8` internal; `final8_public` should be shippable subject to the web-collection licences noted in section 4 (not audited) - not uploaded anywhere.
The page's round 8 clips are the PyTorch synthesis with per-sound jitter seeds, not the ONNX file (the ONNX uses one fixed table).

## 9. Listening page

`listen/index.html` (file://, private: ReadingCraft and teacher recordings). 47 sounds. Per sound: reference real clips first (human teacher take where one exists, ReadingCraft clip, Kaggle clip where one exists), then 1 tiny round 5, 2 round 7, 3 round 8 (c_final, INTERNAL), 4 round 8 public-safe (p_final). Verdict Correct / Close / Wrong, robotic and noise ticks, comment on every row; download `speaker_r8_review_<date>.json` into `round2/reviews/`. No machine number on the page.

## 10. What the numbers cannot say

- Whether any round 8 clip sounds less robotic or more like a person. The meter's best cross-validated AUC was 0.66-0.68; it thinks p352 behind r5 is worse than the old vocoder and c better than p352, which the ear may not agree with.
- v6 is strict and bandwidth-sensitive: even real owner-approved Kaggle clips only score ok 0.36. Differences below about 0.06 ok / top-1 (two standard errors at 235 clips) are noise, and the 5 voices are 5 conversions of the same sounds, not 5 independent samples.
- Single training runs, one seed each; c and p differ in more than the data (warm start vs scratch, 8000 vs 9000 steps), so "public-safe costs 0.07 ok" is a rough reading.
- Copy-synthesis rows for c_joint on ReadingCraft and teacher clips are inflated (it trained on them).
- Stops, g, zh, ng, v, l and quiet th are not fixed by any candidate. g and zh are at 0.00-0.03 in every row: probably too little real data (g and zh have no Chaski clips), not a modelling limit.
- The q8 export and CPU speed on a phone were not checked.

## 11. Next tests

1. Vocoder (most promising): resume `bb_kaggle` (restartable from `ck/bb_kaggle.pt` / `bb_s1000.pt`) to 6000 steps on a quiet GPU, without the Kaggle clips for a public version; copy-synthesis already 0.48 / 0.78 at step 1000 on unseen clips (untouched BigVGAN base was 0.74 / 0.87). Then put it behind the joint acoustic model (train them jointly as in c), check ONNX export and CPU speed; accept about 14 MB int8.
2. High-band target: weight bands above 3 kHz in the mel and waveform losses and add a multi-band discriminator; track section 5 shares next to verifier-ok.
3. Real data for g, zh, ng, v: the listener and the acoustic model both fail there; get more clean takes (teacher recording) before more modelling.
4. A longer public-safe joint run with the wider web data, then the owner's ear on `listen/index.html`.

## Files
`scripts/`: `train_ac8.py` (a, b, c, p), `train_vocbb8.py` (BigVGAN base vocoder), `bigb8.py`, `synth8.py`, `cs_student8.py`, `cs_ck8.py`, `eval8.sh`, `evalv8.sh` (5 voices), `agg8.py`, `persound8.py`, `hiband8.py`, `prep_kaggle8.py`, `export8.py`, `collect_r8.py`, `run_train.sh`, `job1.sh`, `score8.sh`, plus round 6 copies (`score6.py`, `measures6.py`, `meter.py`, `mel_flat_check.py`, `final_table.py`). `res/`: tables and per-clip scores (no audio).

# Speaker round 9: BigVGAN base vocoder, kept in its own mel, trained jointly

**Nobody has listened to any round 9 clip.** Every number below is a MACHINE score from the frozen big listener v6 (`round2/listener_v6/export/listener_v6.pt`, verifier threshold = 10% of wrong clips pass). "ok" = verifier accepts the clip; "top-1" = the listener names the intended sound. Real clips score 0.83-0.89 on teacher/ReadingCraft but only 0.48 on phone-recorded Chaski clips and 0.66 on the web test clips: the listener is strict and bandwidth-sensitive. Differences under about 0.06-0.09 ok are noise (the standard error is in the tables). Spark work dir: `~/kamal/phonics-model/round2/speaker_r9/` (audio, checkpoints, logs stay there). Scripts: `scripts/`. Tables and per-clip scores: `res/`.

## 0. Plain summary

- **Job 1 (mel question): keep BigVGAN base in its OWN mel (fmax 8 kHz) and move the acoustic model to that mel.** Untouched, in its own mel, it keeps real clips (ok 0.65 / 0.87 / 0.50 / 0.67 against real 0.83 / 0.89 / 0.48 / 0.66). Fine-tuned onto our 11 kHz mel for 1000 steps (round 8 route) it loses a lot (0.48 / 0.78 / 0.35 / 0.54) and its mel error is 2.4x larger.
- **Job 2: the vocoder fine-tune in the native mel (public-safe data, 6000 steps) keeps real clips at real level on all four sets** (0.74 / 0.85 / 0.49 / 0.66 against real 0.83 / 0.89 / 0.48 / 0.66), and teacher clips it never saw. The 13 MB student (p352) gets 0.26 / 0.50 / 0.12 / 0.41. So as a copy-synthesis vocoder the problem is solved by the machine meter.
- **Job 3 (joint acoustic + new vocoder, public-safe) did NOT move the whole speaker.** Five voices: verifier-ok 0.16 (round 8 public-safe 0.17, round 8 internal 0.24, round 5 0.08); top-1 0.24 (round 8 public 0.29). Robotic meter 0.50-0.58 (real 0.40-0.47), no better. Of the six always-wrong sounds, **zh and v moved** (zh p 0.01 -> 0.18, top-1 now zh; v p 0.03 -> 0.25, ok 1 of 5 voices); **g, ng, l and quiet th are still wrong.**
- So the strong vocoder is not the bottleneck any more: the acoustic model's mel is. Round 9 does not give a clip that the machine says is more correct than round 8; whether it sounds less robotic is for the owner's ear (page below).
- **Size and speed (job 4): 30.9 MB fp16, 17.0 MB int8 weights, but real-time factor 5.3-6.0 on ONE laptop CPU thread (about 5x SLOWER than real time).** BigVGAN base is 14 M parameters and runs at 22 kHz through the whole upsampling stack with alias-free snake activations. Far above the 15-30 MB / RTF < 1 target in speed. A later round must distil it. The int8 file differs from fp16 by up to 0.35 in waveform (range +-1): not usable without listening; fp16 differs by 0.016.
- Overnight queue (section 6) keeps training on spark; internal-data variants are not finished at the time of writing.

## 1. Job 1: the mel question (copy-synthesis of real clips, v6 top-1 / ok)

Native BigVGAN base mel = n_fft 1024, hop 256, fmax 8000, same log/clamp as ours; ours = fmax 11025. Only that differs. Sets (all real, none used in the public-safe trainings): ReadingCraft first takes (46), web test clips jbdowse + readnaturally (76), Chaski test clips from speakers never used (94; clean = not flagged, at most 8 per sound; 12 sounds only), teacher takes (23; **NOT held out for `bb1000`**: round 8 trained it on teacher clips, see 5). `res/s6_cs_*`.

| clips | n | real | native pretrained (untouched) | bb1000 (r8: fine-tuned onto our mel) | p352 (13 MB student) |
|---|---|---|---|---|---|
| teacher | 23 | 0.70 / 0.83 | 0.61 / 0.65 | 0.65 / 0.48 (seen) | 0.52 / 0.26 |
| ReadingCraft | 46 | 0.65 / 0.89 | 0.70 / 0.87 | 0.70 / 0.78 | 0.63 / 0.50 |
| Chaski test | 94 | 0.94 / 0.48 | 0.91 / 0.50 | 0.93 / 0.35 | 0.88 / 0.12 |
| web test | 76 | 0.66 / 0.66 | 0.64 / 0.67 | 0.61 / 0.54 | 0.51 / 0.41 |

Log-mel L1 against the real clip (mean, lower is better; `res/cs9_*.json`): native 0.14-0.16 (8 kHz mel) / 0.19-0.26 (11 kHz mel); bb1000 0.36-0.40 / 0.34-0.35; p352 0.37-0.41 / 0.34-0.37. Share of power above 6 kHz is within noise of the real clips for native and bb1000 (rows in `res/cs9_*.json`; fricative rows are too few to say more). **Decision: native mel.** Route chosen = the one that keeps real clips closest to real.

## 2. Job 2: vocoder fine-tune in the native mel (`vpub`, public-safe)

BigVGAN base, 82 input channels = 80 native mel + 2 pitch channels (start at zero, so step 0 equals the untouched model), MPD + CQT discriminators from BigVGAN v2 (MIT), mel L1 x45 + multi-resolution STFT x5 + LS-GAN + feature matching, blur augmentation on 50% of items (like a blurry acoustic output), batch 8 x 8192 samples, lr 5e-5 (cosine over 6000), 1.9 s/step on the shared GPU. `scripts/train_vocbb9.py`. Checks at 1000/2000/4000/6000 (copy-synthesis ok; teacher is held out for this run):

| step | teacher | ReadingCraft | Chaski test | web test |
|---|---|---|---|---|
| 0 (native) | 0.65 | 0.87 | 0.50 | 0.67 |
| 1000 | 0.83 | 0.87 | 0.48 | 0.63 |
| 2000 | 0.78 | 0.85 | 0.48 | 0.66 |
| 4000 | 0.74 | 0.83 | 0.49 | 0.63 |
| 6000 | 0.74 | 0.85 | 0.49 | 0.66 |

Fine-tuning helped only the teacher clips (0.65 -> 0.74-0.83, n=23, se 0.09) and is otherwise flat within noise; it never got "clearly worse", so it ran its full 6000 steps. Mel L1 rises a little against native (0.15 -> 0.17 on the 8 kHz mel) because of the blur augmentation. Final = `ck/vpub.pt` (INTERNAL variant `vint`, see 6, is queued).

## 3. Job 3: joint acoustic + vocoder, public-safe (`j9pub`)

Recipe = round 8 `p` (acoustic model from scratch, 3000 acoustic-only steps lr 1e-3, then joint; mel GAN from step 2000; waveform losses; jitter 20 cents; 30% anchor items fed the true mel), with: acoustic mel and BigVGAN both in the native 8 kHz mel; vocoder from `vpub`; waveform path on 8 items cropped to 32 frames (BigVGAN base is far heavier than the student); batch 16, 9000 steps, vocoder lr 5e-5. r4 stop timing/gate, r5 lengths, r6 pitch jitter kept (same acoustic model code and synthesis). `scripts/train_ac9.py`.

**Fix for the always-wrong sounds**: (a) real clips of g, zh, ng, v, l, quiet th drawn about 3x more often (their share of draws 0.29 against about 0.13 before); (b) the audit of training targets (`res/audit_targets9.md`, duration / voiced share / high band against the teacher and ReadingCraft references) found three inconsistent target groups, dropped (10 items): `web_wikimedia` quiet th (voiced 0.54-0.72 and almost no hiss, while real quiet th is voiceless with 50-80% power above 3 kHz), `web_polyu` zh (1.8 s fully voiced, no hiss) and `web_polyu` v (15% above 6 kHz). Judged by statistics only; nobody listened to those targets; (c) 11 real focus-sound clips from the web test set (jbdowse, readnaturally) added as targets (**web test is therefore no longer held out for j9pub**; the vocoder `vpub` itself never saw it); (d) public data has only 1-2 real clips each of g, zh, ng, v, quiet th (Chaski has none of them; l has 32 Chaski clips): data, not modelling, is probably the limit.

Five voices (alice, bella, emma, george, heart), 47 sounds, jitter 20 cents, one clip each (235 clips, se about 0.03), `res/s6_j9pub*`:

| row | v6 top-1 | v6 ok | meter (real 0.40-0.47) |
|---|---|---|---|
| round 5 tiny (a5c_tiny, same acoustic family) | 0.25 | 0.08 | 0.45 |
| round 8 public-safe (p_final) | 0.29 | 0.17 | 0.58 |
| round 8 internal (c_final) INTERNAL | 0.32 | 0.24 | 0.53 |
| **round 9 public-safe (j9pub)** | **0.24** (0.30 / 0.23 / 0.34 / 0.15 / 0.19 by voice) | **0.16** (0.23 / 0.13 / 0.23 / 0.06 / 0.17) | 0.56 (0.50-0.58) |

George is clearly weaker than the other voices in round 9. Per sound (mean p(intended) over 5 voices / voices where ok / most common top-1), the owner's always-wrong list:

| sound | r5 | r8 public | r8 internal | **r9 public** |
|---|---|---|---|---|
| stop-g | 0.01 / 0 / r-er | 0.00 / 0 / long-i | 0.02 / 0 | 0.01 / 0 / long-i |
| digraph-zh | 0.01 / 0 | 0.01 / 0 | 0.02 / 0 | **0.18 / 0 / zh** |
| digraph-ng | 0.14 / 0 / m | 0.01 / 0 | 0.02 / 0 | 0.03 / 0 / r-air |
| cons-v | 0.01 / 0 | 0.03 / 0 | 0.04 / 1 | **0.25 / 1 / v** |
| cons-l | 0.02 / 0 | 0.02 / 0 | 0.03 / 1 | 0.06 / 0 / long-o |
| quiet th | 0.04 / 0 | 0.04 / 0 | 0.02 / 0 | 0.03 / 0 / sh |

High-band share (power above 3 kHz / above 6 kHz, median per class, `hiband9.py`): fricatives r9 69 / 32 % against real 55-74 / 51-54 (r5 74 / 41, r8 public 75 / 32, r8 internal 81 / 50); voiced fricatives r9 7.4 / 1.0 against real 0.8-3.5 / 0.6-1.7; stops+ch r9 11.6 / 3.7 (real 1.6-7.2 / 0.9-1.5, r8 public 21 / 5). So the fricative top above 6 kHz is still short and stops are still a little hissy.

## 4. Job 4: size and speed (laptop, ONE thread, onnxruntime fp32/fp16/int8 weights; `export9.py`)

`round2/speaker_tiny/export/final9_public/`: `tiny_speaker_fp16.onnx` 30.9 MB, `tiny_speaker_q8.onnx` 17.0 MB (fp32 60 MB, not shipped). Acoustic 0.63 M + vocoder 13.95 M parameters. RTF (time / audio length, a 61-frame sound, median of 15 runs, the laptop was lightly loaded): fp32 5.9, fp16 5.3, int8 6.0 (int8 here only stores weights as int8 and converts back, so it is not faster). Max difference from PyTorch: fp32 5e-5, fp16 0.016, int8 0.35 (large). Round 8's 13 MB student speaker ran at RTF 0.24 on the shared spark CPU, so round 9 is about 20x slower. **The owner said a bigger speaker is acceptable if it is the first that sounds real; but this one is 5x slower than real time on one thread and 31 MB, and its machine scores are not better than round 8.** Distillation (BigVGAN base -> a 3-6 M model, with the joint acoustic model) is the next job if the ear likes it. The BigVGAN ONNX needs the replicate padding of its alias-free filters rewritten as a concatenation (done in `export9.py`; the stock export fails on a dynamic-shape error).
The listening-page clips are PyTorch synthesis with per-sound jitter seeds, not the ONNX file (ONNX uses one fixed jitter table). No internal export exists yet (`final9` internal pending, see 6).

## 5. Datasets actually used (clip counts), and corrections

| training | data | counts |
|---|---|---|
| `vpub` (public-safe vocoder, 6000 steps) | LibriTTS dev-clean + VCTK clips (65% of batches; public speech arrays from round 3) and our isolated sounds: Chaski real 272; web_gh_letter_sounds real 17 + converted 169; web_newcastle 12 + 89; web_polyu 41 + 233; web_wikimedia 23 + 184 (total 1040; 365 real + 675 voice-converted) | NO ReadingCraft, NO teacher, NO Kaggle |
| `j9pub` (public-safe joint, 9000 steps) | same isolated sounds minus the 10 dropped targets (1030; web_polyu real 39 + converted 227, web_wikimedia 22 + 183) plus 11 real web-test focus clips (jbdowse, readnaturally); vocoder init from `vpub`; BigVGAN v2 discriminators (MIT, training mix not audited) | NO ReadingCraft, NO teacher, NO Kaggle |
| `vint` (INTERNAL vocoder, queued) | everything above + ReadingCraft real 46 + converted 439, teacher real 14 + converted 152, Kaggle phoneme set 37 | **INTERNAL ONLY** |
| `j9int` (INTERNAL joint, queued) | j9pub's data + ReadingCraft, teacher, Kaggle | **INTERNAL ONLY** |

Web collections' licences were not audited ("public-safe" = no ReadingCraft, teacher or Kaggle audio only). **Correction to round 8:** `bb_s1000` / `bb_kaggle` were said to have been trained without teacher clips; `train_vocbb8.py` dropped only ReadingCraft, so they DID see 14 real + 152 converted teacher clips. The teacher row for `bb1000` in section 1 is therefore not held out. Also `bb_kaggle.pt` and `bb_s1000.pt` are the same step-1000 checkpoint.

## 6. Overnight queue on spark (started by the lead, pid 3343435, `scripts/overnight_queue_live.sh`)

Runs one stage at a time until 2026-12-15 11:00 PKT: `j9pub` (done) -> `vint` (internal vocoder, 3000 steps from `vpub`) -> `j9int` (internal joint, 8000 steps) -> extensions `j9pub_x1, x2 ...` (public-safe joint continued 3000 steps each from the previous checkpoint, lr 2e-4). Status: `logs/overnight_status.log` (copy in `res/`). Dry-start check of each command: j9pub, j9int and the extension passed (25 steps); `vint` dry start failed only because the dry-run wrapper added a flag it does not take (wrapper bug, not in the live command); the live `vint` command was tested separately for 6 steps and runs. Nothing of the queue's output is evaluated here.

## 7. Listening page

`listen/index.html` (file://; private: it holds ReadingCraft and teacher recordings). 47 sounds; per sound: real references (teacher, ReadingCraft, Kaggle where they exist), then 1 round 5 tiny, 2 round 8 public-safe, 3 round 9 public-safe; then 10 copy pairs (the same real recording through p352 and through the new vocoder `vpub`): g, zh, ng, v, l, quiet th, s, sh, a, p. Verdict, robotic and noise ticks and a comment on every row. Saves `speaker_r9_review_<date>.json`; put it in `round2/reviews/`. Built with the round 4 builder (`scripts/build_review_page.py` = the round 5 copy that adds section headings). An internal row (4) is added when `j9int` exists.

## 8. What the numbers cannot say

- Whether any round 9 clip sounds less robotic or more real. The meter (cross-validated AUC about 0.66) says no gain; the listener says no gain overall; both are machine estimates.
- v6 is strict: real owner-approved Chaski clips pass at only 0.48. "Real-level copy-synthesis" means the vocoder does not lower the listener's score; it does not mean it sounds identical.
- Single runs, one seed each; j9pub differs from round 8 `p` in the vocoder, the mel, the dropped targets, the oversampling and the crop-based waveform loss, so which of these cost or gained anything is not separated. Round 9's own acoustic model is the same size and recipe.
- g, ng, l and quiet th: still wrong; public data has 1-2 real clips of most of them, so more clean real takes are needed, not more modelling.
- The pitch-jitter table, int8 export and speed on a phone were not checked (the laptop is not a phone).
- Sections 1-2 sets differ in size (23-94 clips): teacher rows move by 0.09 from noise alone.

## 9. Next

1. Ear check of `listen/index.html`, especially the copy pairs (vocoder alone) and zh / v.
2. If the ear likes the vocoder: distil BigVGAN-base + acoustic model to a fast model (RTF < 1 on one thread) using `vpub` as the teacher on synthetic mels.
3. More real takes of g, ng, quiet th, l, v (teacher recording), then retrain j9pub.

## Files
`scripts/`: `cs9.py`, `mk_sets9.py`, `mel8.py`, `bigb9.py`, `train_vocbb9.py`, `train_ac9.py`, `synth9.py`, `eval9.sh`, `evalv9.sh`, `score9.sh`, `agg9.py`, `persound9.py`, `hiband9.py`, `meter9.py`, `audit_targets9.py`, `mk_webval9.py`, `export9.py`, `collect9.py`, `overnight_queue.sh`, copies of the round 8 helpers. `res/`: tables, per-clip scores, audit, status log (no audio).

## 10. Overnight stages scored (2026-12-15; machine scores, nobody has listened)

Same listener (v6, 10% verifier), same 5 voices x 47 sounds, same synthesis (`score_overnight.sh`, `pool9.py`; tables in `res/pool_overnight.md`, `res/persound_overnight_focus.md`, per-clip `res/s6_*`). `vint` (internal vocoder alone, 3000 steps) is a vocoder, not a speaker: not scored as one. Snapshots (`*_s1500`, `_s4500` etc.) were not scored.

| stage | data tier | steps | v6 verifier-ok (se about 0.025) | v6 top-1 | ok diff vs j9pub (paired) |
|---|---|---|---|---|---|
| j9pub | public | 9000 | 0.166 | 0.243 | |
| j9pub_x1 | public | +3000 | 0.191 | 0.281 | +0.026 +/- 0.018 |
| j9pub_x2 | public | +6000 | 0.191 | 0.268 | +0.026 +/- 0.019 |
| j9pub_x3 | public | +9000 | 0.187 | 0.260 | +0.021 +/- 0.019 |
| j9pub_x4 | public | +12000 | 0.196 | 0.285 | +0.030 +/- 0.020 |
| j9pub_x5 | public | +15000 | 0.196 | 0.247 | +0.030 +/- 0.020 |
| j9int | INTERNAL | 8000 | 0.221 | 0.345 | +0.055 +/- 0.030 |

**Verdict: no public overnight stage beats j9pub by more than noise** (best x4/x5: +0.03 ok, 1.5 standard errors; x4 top-1 +0.043 +/- 0.024). Extensions are flat from x1 on. The internal j9int is the only row near significance (+1.8 se ok, +3.2 se top-1) and it cannot ship. Export therefore stays `speaker_tiny/export/final9_public` (j9pub). Still wrong in all 5 voices (ok 0/5): g, quiet th, voiced th, long oo, qu, ng (x1-x5: ng 0/5 except x5), l (x5 1/5), r-air, short oo, short e, b, ck, z, f, s... (x4: 27 sounds at 0/5; j9pub 28; j9int 23). v is ok in 1-3 of 5 voices for x1-x5; zh 0/5 in every public stage, 3/5 in j9int (but j9int loses v: 1/5, p 0.06).
Listening page for the ear: `listen_cfg_r9b.json` built with `scripts/build_review_page_r9b.py` (mp3 mono, Correct/Wrong): per sound a public real web reference first, then j9pub_x4, then j9pub. Built page and audio are kept outside git.

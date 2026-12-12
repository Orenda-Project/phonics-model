# Speaker round 7: a better vocoder (job 1 done; job 2 one rung done, second rung stopped at step 2,500; jobs 3-4 done for the 13 MB rung)

**Status 2026-12-12 evening.** Spark has been offline all day and the owner ruled: no training on spark (and never `resume_all.sh` there). All round 7 vocoder training therefore ran on the laptop GPU (Quadro T2000, fp32, batch 4) after Colab refused a T4 (412). Done: the ceiling test (section 1), the 13.3 MB student `p352` (section 2), local scoring (section 3), the listening page `listen/index.html` and the export `round2/speaker_tiny/export/final7/` (ONNX surgery, section 4). Not done: the 6.7 MB rung `p248` was stopped early at step 2,500 (owner request; round 7 paused until spark returns); the big listener v6 has NOT scored any student (spark offline).

**Nobody has listened to any round 7 clip.** Every number is a machine score and each row says which meter it came from: v6 = frozen big listener (spark, section 1 only); v5 = the tiny 3 MB listener (laptop, verifier threshold at 10% wrong-pass); mel L1 (our 80-mel, active frames); "meter" = the round 6 robotic meter (relative only). Only the owner's ear can say whether anything sounds real.
Laptop scratch (not in repo): `/tmp/claude-1000/s/305642130852/scratchpad/r7/`. Scripts: `scripts/`. Tables: `res/`.

## 1. Ceiling test: does a good vocoder keep the real-clip score? (job 1, DONE)

Copy-synthesis: the 69 real reference clips of round 6 (23 human teacher takes, 46 ReadingCraft clips; ReadingCraft is used as a TEST reference only) -> mel computed with each vocoder's own settings and sample rate -> vocoder -> 22.05 kHz wave. Scored by the frozen listener v6 exactly as in round 6 (`scripts/score6.py`): "top-1" = the listener hears the intended sound; "ok" = the verifier accepts it (threshold: 10% of wrong clips pass). Mel L1 = natural-log 80-mel difference to the real clip on active frames (lower is closer; the HiFi-GAN rows cannot reach below ~0.3 because its mel stops at 8 kHz). Meter = round 6 robotic meter (relative only; it does not tell real from synthetic: real rows 0.40-0.47).
`scripts/ceiling.py`, `scripts/table7.py`, raw table `res/ceiling_table.md`.

| row (params) | human top-1 / ok | ReadingCraft top-1 / ok | mel L1 human / RC |
|---|---|---|---|
| **real clip** | 0.70 / 0.83 | 0.65 / 0.89 | - |
| tiny vocoder, round 4/5 (1.43 M, our mel + F0) | 0.57 / **0.17** | 0.57 / **0.43** | 0.49 / 0.35 |
| HiFi-GAN V1 "universal" (13.9 M, 22.05 kHz, 80 mel, fmax 8 kHz) | 0.74 / 0.74 | 0.70 / 0.83 | 0.32 / 0.29 |
| BigVGAN v2 22 kHz 80 mel (112 M) | 0.70 / 0.74 | 0.70 / 0.89 | 0.11 / 0.09 |
| BigVGAN base 22 kHz 80 mel (14 M, fmax 8 kHz) | 0.61 / 0.74 | 0.74 / 0.87 | 0.22 / 0.19 |
| Vocos mel 24 kHz (13.5 M, 100 mel) | 0.61 / 0.57 | 0.67 / 0.85 | 0.17 / 0.18 |
| Griffin-Lim, 64 iterations, our 80 mel (floor, no network) | 0.74 / 0.61 | 0.63 / 0.80 | 0.11 / 0.10 |
| HiFi-GAN universal, weights fp16 | 0.74 / 0.70 | 0.70 / 0.83 | |
| HiFi-GAN universal, weights int8 (per channel, simulated) | 0.74 / 0.70 | 0.70 / 0.83 | |
| BigVGAN base, weights int8 | 0.61 / 0.74 | 0.74 / 0.87 | |
| BigVGAN v2, weights int8 | 0.70 / 0.74 | 0.67 / 0.89 | |

Reading it (machine only):
- **Yes, a good vocoder keeps the real-clip score.** HiFi-GAN universal, BigVGAN (both sizes) and Vocos give 0.70-0.74 top-1 and 0.74-0.89 ok on the same clips where our tiny vocoder gives 0.57 and 0.17-0.43. So the old vocoder is the measured loss at this step, as round 6 said.
- **The listener is not very sensitive.** Griffin-Lim, a no-network phase guess that sounds buzzy to any ear, also keeps 0.61-0.74 / 0.61-0.80. So "keeps ~0.85" is a necessary test, not proof of "sounds real". The tiny vocoder fails it; the others pass it. The ear must rank the passing ones.
- Weight-only int8 (and fp16) changes nothing measurable for HiFi-GAN V1 (0.70-0.74 / 0.70-0.83) and BigVGAN base: 14 MB of weights keeps the score.
- Not a mel problem: the full-band 22 kHz mel (our setting) is enough; I did not need the 24 kHz / more-bands branch of the plan (job 2, second case). Vocos at 24 kHz / 100 mel is not better than 22 kHz / 80 mel.
- Caution: HiFi-GAN universal and BigVGAN base use a mel that stops at 8 kHz, ours goes to 11.025 kHz. They cannot be dropped behind our acoustic model without retraining (a first drop-in attempt of BigVGAN base on our mel was invalid for this reason and is not reported). BigVGAN v2 22 kHz 80 mel (fmax = Nyquist) matches our mel exactly.

### Licences of the pretrained vocoders (checked 2026-12-12 from the HF model cards / repo files)
| model | code + weights licence | training data (as stated by the publisher) | note |
|---|---|---|---|
| Vocos `charactr/vocos-mel-24khz` | MIT (card) | LibriTTS | public-safe |
| BigVGAN v2 `nvidia/bigvgan_v2_22khz_80band_256x` | MIT (card + LICENSE file) | "diverse audio: speech in many languages, environmental sounds, instruments" (many public sets, licences differ) | weights MIT; data mix not audited. Used here as the source of the pretrained discriminators and as a copy-synthesis reference. |
| BigVGAN base `nvidia/bigvgan_base_22khz_80band` | MIT | LibriTTS + VCTK + LJSpeech | public-safe |
| HiFi-GAN universal V1 (`csdc-atl/hifigan-universal_v1`, a re-upload of the author's UNIVERSAL_V1 checkpoint) | code MIT (jik876/hifi-gan); **the mirror's card states no licence** | not stated on the mirror | **licence of the weights UNVERIFIED**; do not ship until checked against the original repo |
| nnAudio (CQT code needed by the BigVGAN discriminator) | MIT | - | build-time only |


## 2. Student vocoder (job 2): what was trained

- Architecture `voc7.GenS`: HiFi-GAN V1 layout (upsample 8,8,2,2; ResBlock kernels 3,7,11), input = our 80-mel + 2 pitch channels (same interface as the old vocoder, so it drops in behind any acoustic model). Width 352 = 6.65 M params = **13.3 MB fp16 / 6.7 MB int8**; width 248 = 3.3 M params = 6.7 MB fp16.
- Init: channel-pruned copy of `speechbrain/tts-hifigan-libritts-22050Hz` (**Apache-2.0**, trained on LibriTTS; its `weight_norm` folded). A pruned-pretrained start was far ahead of a from-scratch one (mel L1 0.97 at step 200 vs 0.94 at step 800), so the from-scratch control was dropped.
- Losses: 45 x mel L1 + 5 x multi-resolution STFT + least-squares GAN + 6 x feature matching with BigVGAN v2's MPD and CQT discriminators (MIT; warm start). 50% of the input mels are blurred (time and frequency Gaussian + shrink, calibrated in `blur_calib.py` to the flatness of the acoustic model's mels) so the vocoder learns to cope with predicted mels. Segment 4096, lr 1e-4 cosine, 8000 steps.
- Data (public-safe): LibriTTS dev-clean (3.0 h, CC BY 4.0, downloaded inside the training machine) + 392 own clips: web-harvest samples, Chaski, tiny/Piper model outputs. **No ReadingCraft clip and no human-teacher clip was used for training or uploaded anywhere.** The export is therefore public-shippable subject to the licences above (BigVGAN v2's own training mix is not audited).
- Where it ran: first 600 steps on Colab (owner's account, T4), the rest on the laptop GPU (checkpoint every 500 steps). `p352`: mel L1 1.08 at step 1 -> 0.33 at step 8000 (training batches).
- `p248` (laptop, started after p352): the HF download of the BigVGAN discriminator file stalled on the laptop, so its discriminators were warm-started from the p352 run's adapted MPD/CQT (same pretrained source); init is the pruned speechbrain generator. STOPPED at about step 2,700 of 8000 on the owner's request (checkpoint at step 2,500 kept in the laptop scratch dir); it has no scores, page row or export. Round 7 is paused until spark returns.

## 3. Scores (machine only)

**Copy-synthesis of real clips (real clip -> our mel + F0 -> student), v5 tiny listener, top-1 / verifier ok** (human n=23, ReadingCraft n=46; ReadingCraft is test material only):

| row | human | ReadingCraft | mel L1 (all 69) |
|---|---|---|---|
| real clip | 0.83 / 0.87 | 0.96 / 0.98 | - |
| p352 fp32 | 0.83 / 0.91 | 0.93 / 1.00 | 0.369 |
| p352 weights fp16 | 0.83 / 0.91 | 0.93 / 1.00 | 0.369 |
| p352 weights int8 | 0.83 / 0.91 | 0.91 / 1.00 | 0.369 |

On the 13 sounds that have an old-vocoder copy from round 6: v5 listener real 0.85 / 0.92, old tiny vocoder 0.85 / 1.00, p352 0.85 / 0.92. **The v5 tiny listener does not separate the old vocoder from the new one** (the big v6 listener did: old 0.17-0.43 ok). So these v5 rows show "the student does not lose anything", not "the student is better". Mel L1 against the real clip (v6-table style, own implementation): old tiny vocoder 0.49 human / 0.35 RC (section 1) -> p352 0.37 overall.

**Robotic meter (round 6, relative; real clips 0.40-0.47):** real human 0.47, real RC 0.40; **p352 copy-synthesis human 0.73, RC 0.58**; on the 13 shared sounds old vocoder 0.49 vs p352 0.65. `crest_f` x real: 0.98-1.01 (spectral peakiness matches). **So by this meter the new vocoder is not closer to real than the old one on copied clips; it gets worse.** I do not know why (candidates: pitch-micro-variation and harmonic measures in the meter, my F0 conditioning); it must be checked by ear.

**Behind the acoustic model (r5 public-safe `ac_v5a`, voice alice, method seedvc, natural lengths, gate -8.5; v5 listener, 47 sounds):**

| row | top-1 / ok | meter | crest_f x real |
|---|---|---|---|
| r5 tiny as shipped (old vocoder, trained jointly with the acoustic model) | 0.57 / 0.74 | 0.47 | 0.91 |
| r5 acoustic model + p352 student | 0.55 / 0.72 | 0.67 | 0.87 |

**The student does not improve the full tiny speaker.** The acoustic model's mels are blurrier than real ones; a vocoder that is faithful to its input also reproduces the blur, whereas the old vocoder was trained end to end with it. The ceiling test and the copy-synthesis rows show the vocoder is no longer the loss on real mels; the acoustic model is now the limit (the earlier BigVGAN v2 drop-in showed the same). A real improvement of the full speaker needs a sharper acoustic model (round 6 candidate 7c direction), not a bigger vocoder. The 7c run behind the new vocoder (job 3, INTERNAL ONLY) was not done: its checkpoint lives on spark.

## 4. Size, speed and export (job 2 curve, part)

| model | params | fp16 | int8 weights | speed |
|---|---|---|---|---|
| old tiny vocoder (r5 export total) | 1.43 M | 4.8 MB (whole speaker) | - | RTF 0.067 |
| `p352` student, whole speaker (acoustic + vocoder) | 6.65 M voc | **14.7 MB** | **8.1 MB** | RTF 0.6-0.67, 1 thread, laptop CPU while the GPU was training (busy machine, rough) |
| `p248` | 3.3 M voc | about 7.3 MB | about 4.5 MB | not measured |

Pretrained references (job 1 size_speed): HiFi-GAN V1 fp32 RTF 0.46; BigVGAN v2 cannot be exported to ONNX cleanly. The student is about 10x slower than the old vocoder on CPU, a real cost for the phone target.

`export/final7/`: made by ONNX surgery: the r5 graph (`ac_v5a`) is cut at the vocoder input, the old vocoder dropped, the student plus output gate (-8.5) plus length trim merged in. Same four inputs and `wave` output as final5, `say_example.py` works. ONNX vs PyTorch student max abs difference: fp32 1e-6, fp16 3e-4, int8 0.017 (waveform range +-1). `tiny_speaker_meta.json` has the licences (speechbrain Apache-2.0 init, BigVGAN v2 MIT discriminators, data tiers).

## 5. Listening page
`listen/index.html` (open from file://): all 47 sounds, reference first (human teacher take where one exists, ReadingCraft clip; `aw-au` has no reference clip), then 1 tiny r5, 2 tiny r7 (p352); ten sounds also get the pair "real through the OLD tiny vocoder" vs "real through the NEW vocoder". Verdict, robotic and noise ticks, comment, download `speaker_r7_review_<date>.json` into `round2/reviews/`. No machine number appears on the page. Clips on it are model outputs and teacher/ReadingCraft references; keep the page private.

## 6. What these numbers cannot say
- Whether anything sounds real or less robotic: no one has listened. The only automatic measure that separates vocoders well (big listener v6) could not be run (spark offline); the tiny v5 listener cannot tell old from new vocoder, and the robotic meter says the new one is worse on copied clips.
- The size-vs-score curve has two points (13.3 MB done, 6.7 MB stopped early) and no 3 MB or 25 MB rung; the 3 MB and 25 MB / 112 MB reference points are only in the ceiling table (pretrained, other vocoders).
- Single runs, 8000 steps (about 1/10 of the planned budget on the laptop), one seed; differences of 0.02-0.05 in top-1 on 23-69 clips are within noise.
- The licence of the HiFi-GAN universal mirror is unstated; the export does not use it. BigVGAN v2's own training data was not audited.
- Resume (if needed): laptop `run_local.sh NAME WIDTH STEPS BS` in the scratch dir (restarts from its checkpoint); on spark only ONE run at a time with few workers, and only with the owner's go. Do NOT use `scripts/resume_all.sh` (it starts four runs).

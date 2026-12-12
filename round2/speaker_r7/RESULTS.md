# Speaker round 7: a better vocoder (PARTIAL: job 1 done; jobs 2-4 not finished)

**Status 2026-12-12 14:55.** Job 1 (ceiling test) is finished and is the decisive result. The student-vocoder trainings (job 2), the acoustic-model scoring (job 3), the listening page and the `final7` export (job 4) are NOT done: spark went offline at about 13:10 (tailscale: offline, last seen 1 h ago) with the first 700-800 steps of four trainings lost (no checkpoint yet), and was still unreachable at 14:55. Everything needed to finish is written and tested up to the training step: run `scripts/resume_all.sh` on spark, then `scripts/eval_rungs.sh p176 p248 p352 h512`, `scripts/collect_r7.py` + `round2/speaker_r4/scripts/build_review_page.py`, `scripts/export7.py` (tested on a random-weight student: fp16 4.80 MB, int8 3.1 MB, ONNX matches PyTorch to 1e-4).
Also found: the first drop-in test of the pretrained vocoders behind the acoustic model: BigVGAN v2 (mel matches ours) on the r5 acoustic model scored top-1 0.32, verifier ok 0.02 (r5 tiny: 0.40 / 0.19), flatter spectrum (crest 0.75x real) and meter 0.63 (r5 tiny 0.47). So behind the acoustic model the good vocoder alone does NOT help: the blurred predicted mel, not the vocoder, becomes the limit. That is why the student vocoders take the pitch as input and are trained on degraded mels.

**Nobody has listened to any round 7 clip.** Every number below is a machine score (frozen listener v6 verifier, signal measures, the round 6 "robotic meter"). Only the owner's ear can say whether anything sounds real.
Spark: `~/kamal/phonics-model/round2/speaker_r7/` (audio and weights stay there). Scripts: `scripts/`. Tables: `res/`.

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

## 2. Size ladder (job 2): what is running and how to resume

Design (all code in `scripts/`; nothing here has a result yet unless a table below says so):
- Student vocoder `voc7.GenS`: HiFi-GAN-style generator (transposed-conv upsampler 8x8x2x2, three residual-block kernels), input = our 80-mel + 2 pitch channels (same interface as the old vocoder, so the acoustic model plugs in unchanged), plain convs (clean ONNX). Widths 176 / 248 / 352 / 512 -> 1.7 / 3.3 / 6.7 / 13.9 M parameters = 3.4 / 6.7 / 13.3 / 27.9 MB fp16 (about half of that as int8 weights).
- Training `train_voc7.py`: LibriTTS + VCTK + our non-ReadingCraft isolated-sound clips (public-safe default), loss = 45 x mel L1 + 5 x multi-resolution STFT + LS-GAN + feature matching with the PRETRAINED BigVGAN v2 discriminators (multi-period + CQT, warm start, trained on, every 2nd step) ; 50% of the input mels are degraded like the acoustic model output (time/frequency smoothing + shrink, calibrated in `blur_calib.py` to 0.78x per-band std and 0.43x roughness). Segment 4096, batch 16, cosine learning rate, 8000 steps.
- Rungs: `p176`, `p248`, `p352` = channel-pruned copies of the pretrained HiFi-GAN V1 universal generator, then trained as above; `h512` = the pretrained HiFi-GAN V1 itself, fine-tuned to our mel (fmax 11.025 kHz instead of 8 kHz) and our pitch input.
- Finding while building: a student initialised from the pretrained generator is far ahead of one trained from scratch at the same step (248-wide: mel L1 0.97 at step 200 after pruning vs 0.94 at step 800 from scratch; 512-wide fine-tune 0.52 at step 300). The scratch control was stopped at step 800 and is not a result.
- Spark was unreachable for more than an hour after the first 700-800 steps (the shared machine went offline), so these runs restart from zero. Resume everything with `~/kamal/phonics-model/round2/speaker_r7/scripts/resume_all.sh` (checkpoints every 500 steps; the runs continue from `ck/<name>.pt`).

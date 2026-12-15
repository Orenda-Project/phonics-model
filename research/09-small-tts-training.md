# How small TTS models are trained for quality (research 09, 2026-12-15)

Budget: 15 searches, 3 page fetches. Anything not seen at a source is marked UNVERIFIED. Search snippets were thin on fricative-specific fixes, so section C is partly engineering judgement (marked).

## Findings
| Model | Size / speed | Licence | Phoneme ids / fine-tune |
|---|---|---|---|
| Piper (VITS) | low = 16 kHz, medium/high = 22.05 kHz. Ours: 63 MB, 19.5 MB int8, RTF 0.15 | Old rhasspy/piper MIT but archived Oct 2025. New OHF-Voice/piper1-gpl is GPL-3.0. Checkpoint dataset card says MIT; per-voice data licences UNVERIFIED | Yes (espeak ids, `phoneme_id_map`). Fine-tune script in TRAINING.md |
| MB-iSTFT-VITS | RTF 0.066 on one i7 thread, 4.1x faster than VITS; decoder was 0.819 of VITS 0.849 | Repo licence UNVERIFIED | Same VITS front end; configs in repo |
| Matcha-TTS | about 18.2 M params; RTF 0.017-0.5, sources disagree | MIT code; VCTK model data CC BY 4.0 | ids possible; ONNX export exists |
| Kokoro-82M | 82 M; trained on a few hundred hours, includes synthetic audio from closed TTS | Apache-2.0 weights | IPA labels; fine-tune scripts UNVERIFIED |
| KittenTTS nano 0.8 | 15 M, about 50 MB, 25 MB int8, 24 kHz, StyleTTS2-based | Apache-2.0 (v2 weights are not open) | training data UNVERIFIED |
| Supertonic | 66 M, RTF about 0.015 on M4 Pro | OpenRAIL-M weights: use restrictions, not clean MIT/Apache | no training code seen |
| Nix-TTS | 5.23 M, 11.9x real time on i7 (distilled from VITS) | UNVERIFIED | distillation recipe |
| Vocos | 13.5 M, 169x real time on CPU vs HiFi-GAN 5.84x (14 M) | UNVERIFIED | ISTFT head, fast |

Not checked: VITS2, LightSpeech numbers, BigVGAN-tiny, WaveNeXt, HiFi-GAN V2 size.

## (A) Top 3 routes
| # | Route | Size / speed | Licence | Effort | Main risk |
|---|---|---|---|---|---|
| 1 | Our own VITS (Piper medium config, 22.05 kHz) pretrained from scratch on CC BY connected speech, then fine-tuned on isolated sounds | 19.5 MB int8, RTF 0.15 (already measured) | Clean if we train from our own data and the MIT-era code | Medium | Fricative noise needs high noise scale; isolated style may not stick |
| 2 | Same, with MB-iSTFT-VITS decoder | smaller decoder, RTF about 0.07 | Check repo licence | Medium | Multi-band aliasing on hiss; fewer practitioner reports |
| 3 | Small flow-matching acoustic model (Matcha-style, shrunk) with explicit durations plus pretrained iSTFT vocoder | needs under 6 M acoustic plus vocoder to fit 20 MB | MIT/CC BY | High | Size budget; MSE-style regression over-smooths and sounds metallic |

Best duration control is in route 3. Route 1 is cheapest because it already meets size and speed.

## (B) Recipe for route 1
- Data: VCTK and LibriTTS-R (both CC BY 4.0, from memory, UNVERIFIED here). Phonemise with espeak to our 47-symbol ids. Add a Kokoro-generated corpus of blends and words only after checking output licence (see below).
- Audio: 22.05 kHz, 1024 FFT, hop 256, 80 mel bins, fmax 11025 (not 8000). Fricative energy sits at 4-10 kHz, so 16 kHz "low" is wrong for us.
- Config: Piper medium. Do not drop below 22.05 kHz.
- Pretrain: from scratch about 1000-2000 epochs (Piper's own figure: about 2000 from scratch, plus about 1000 fine-tuning). Stop when `loss_disc_all` flattens. Large memory means a big batch; Piper's example is 32 on 24 GB.
- Fine-tune: add an `alone` token and a held-sound flag. Mix isolated clips with 3-5x as many connected clips so the model keeps its noise generator (mixing ratio is a judgement, UNVERIFIED). Lower LR than pretrain; freeze text encoder only if sounds drift. Few minutes of isolated clips is below any documented minimum; none found.
- Safe augmentation: gain, small speed change, trimmed silence, added room-free noise. Avoid pitch shifts that move the formants of vowels. Never reverse or splice.
- Duration: at export, bypass the stochastic duration predictor for `alone` items and feed fixed frame counts per phoneme (fricatives and nasals held 0.5-0.8 s, plosive plus schwa short). This is a code change, not a documented Piper option.
- Plosives: train "buh", "puh" as consonant plus schwa so the burst has a following vowel.

## (C) Five cheap fixes now
1. Resynthesise real recorded fricatives through our vocoder from true mels. If they fail, the vocoder is the fault; swap in a vocoder pretrained on VCTK/LibriTTS (Vocos, 169x real time on CPU) as a test.
2. Check sample rate and fmax. Use 22.05 or 24 kHz and fmax at Nyquist.
3. If the acoustic model uses L1/MSE mel loss, add noise-conditioned or flow-matching output. A Sony paper ties metallic artefacts to over-smoothed mels from MSE.
4. In VITS, raise inference noise_scale (default 0.667) toward 0.8-1.0 and noise_w; your buzz at low scale fits "no noise, no hiss". Anecdote: so-vits-svc users raise it to 0.9 against robotic highs.
5. Train the vocoder on connected speech plus clips with multi-period and multi-resolution discriminators and an STFT loss (standard practice; no source read, UNVERIFIED).

## Other answers
- Low-data fine-tuning: no source gave a minimum for style adaptation. One StyleTTS2 report fine-tuned at LR 1e-4, batch 16, 12 k steps; a Bayesian PEFT paper tuned only linear modules. Both are single cases.
- Isolated phoneme TTS: found no prior work or open dataset. The IPA Handbook audio at uvic.ca has unclear terms. Wikimedia Commons IPA chart files (uploader Peter Isotalo) exist, licence UNVERIFIED; if CC BY-SA, share-alike may reach the weights. Hugging Face, Kaggle and Lingua Libre were not searched.
- Distillation: Nix-TTS distils VITS to 5.23 M. A 2025 paper trains Matcha (20.9 M) on teacher output. Whether KittenTTS does this is UNVERIFIED. Kokoro admits synthetic audio from closed TTS; its own output licence is Apache weights, but check before using it as a teacher.
- Quantisation: int8 took our Piper model from 63 to 19.5 MB.
- Evaluation: wav2vec2 espeak models give PER (Nix-TTS used wav2vec2 PER). No source on UTMOS or on short clips; I expect CTC models to delete 0.3 s sounds (UNVERIFIED). Prefer a 47-way classifier trained on real clips, plus ear.

## (D) Sources
- https://github.com/rhasspy/piper/blob/master/TRAINING.md
- https://huggingface.co/datasets/rhasspy/piper-checkpoints
- https://github.com/OHF-Voice/piper1-gpl/releases
- https://huggingface.co/hexgrad/Kokoro-82M
- https://huggingface.co/KittenML/kitten-tts-nano-0.8
- https://github.com/KittenML/KittenTTS
- https://betterstack.com/community/guides/ai/kitten-tts-2/
- https://huggingface.co/Supertone/supertonic
- https://arxiv.org/pdf/2210.15975
- https://arxiv.org/abs/2306.00814
- https://arxiv.org/pdf/2309.03199.pdf
- https://huggingface.co/litert-community/Matcha-TTS
- https://arxiv.org/pdf/2203.15643
- https://arxiv.org/pdf/2512.17356
- https://sony.github.io/ai-research-code/tvc-gmm/project_page/index.html
- https://github.com/voicepaw/so-vits-svc-fork/discussions/645
- https://arxiv.org/pdf/2402.12220
- https://arxiv.org/pdf/2602.05770
- https://raw.githubusercontent.com/yl4579/StyleTTS2/main/README.md
- https://zenodo.org/records/5846137
- https://uvic.ca/humanities/linguistics/resources/ipa/audio/index.php
- https://www.Wikipedia.org/wiki/File:Voiced_alveolo-palatal_sibilant.ogg

# 02 - Which model or method for isolated phonics sounds

Date: 2026-12-11. Scope: pick a tiny model (or a non-model route) that says the 44 English phonemes in isolation, the way a phonics teacher does.

How to read this file:
- "Verified" means I read it on the URL given. "UNVERIFIED" means I did not see it on a page, or sources disagree.
- Sections marked "Our design (engineering judgement)" are my reasoning, not facts from a source. Numbers there (hours, clip counts) are guesses and are labelled as such.
- About 24 searches/fetches were used. Some pages were only read through a summary tool, so exact licence text should be checked in the repo's LICENSE file before shipping.

## 0. Short answer

1. **For 44 fixed sounds in one voice, recorded clips beat any model.** A model is only worth it when we need new voices/accents, blending (c-a-t), other languages (Urdu) or variable lengths.
2. **No existing tiny TTS is documented to say a single phoneme well.** I found no paper or model card that tests it. Every tiny model below was trained on whole sentences. Treat "single-phoneme utterance works" as unproven for all of them. The test is cheap (section 6).
3. **Best fine-tune base with a real recipe: Piper (VITS)**, because it accepts raw phoneme ids and has a written fine-tune recipe. Its risk is the alignment step (MAS) on one-token inputs.
4. **Best design for our need: an explicit-duration model** (we give the duration of each phoneme; no learned alignment). That avoids the main failure on very short inputs. No off-the-shelf tiny model does this with published training code; we would build it (section 4).
5. **New 2026 tiny models exist** (Pocket TTS 1.9M/7M/18M, tiny-voca 4.5M, TinyTTS 1.6M, Inflect-Micro 9.4M). Most do not publish training code. Only Piper and StyleTTS2 (and Matcha) have clear public training recipes.

## 1. Comparison table (small phoneme-input TTS)

Columns: phoneme input = can we feed phonemes with no text front end; duration = explicit per-phoneme control.

| Model | Params | File size | Phoneme input | Explicit duration | Licence code / weights | Fine-tune recipe | On-device runtime | Data need (documented) |
|---|---|---|---|---|---|---|---|---|
| **Piper (VITS)**, now OHF-Voice/piper1-gpl | UNVERIFIED (medium quality voices; not on page) | UNVERIFIED | Yes: `--data.data_type phoneme_ids` (CSV `file|text|ids`) and raw phoneme text mode | No per-phoneme control; learned duration predictor, global length scale (UNVERIFIED, from older docs) | Code GPL-3.0 / weights: per voice, UNVERIFIED | Yes: `--model.warmstart_ckpt` | ONNX (`export_onnx`); onnxruntime; browser ports exist (UNVERIFIED) | No hard minimum; under ~5 h fine-tune about 2,000 epochs; 10-15 h about 650-850 epochs |
| **Kokoro-82M** (StyleTTS2 + iSTFTNet) | 82M | UNVERIFIED | Yes via misaki G2P output (phoneme string) | No | Weights Apache-2.0 UNVERIFIED | No official training code found; community StyleTTS2-based German fine-tune exists | ONNX community ports (UNVERIFIED) | Original: ~1000 A100 hours (model card) |
| **StyleTTS2** | UNVERIFIED | UNVERIFIED | Phonemes from phonemizer; text aligner is pretrained at 24 kHz | Duration predictor, no per-phoneme control | UNVERIFIED (check LICENSE in repo) | Yes: `train_finetune.py` + `config_ft.yml` | Not designed for phone; diffusion + SLM too heavy | Anecdote: 30 min single speaker gives a "decent replica"; 4 h near perfect |
| **Matcha-TTS** | UNVERIFIED | UNVERIFIED | Fork `feature/train-on-phonemes` takes IPA (Hebrew+English model) | Duration predictor; script to extract phoneme alignments from a trained model | MIT (third-party pages say so; UNVERIFIED on official repo) | Maintainer wiki: not tested on small data, fine-tuning "should" work better than scratch | ONNX exporter in repo; step count fixed at export | Not documented |
| **KittenTTS** v0.8 nano / micro / mini | 15M / 40M / 80M | nano 56 MB (int8 25 MB); micro 41 MB; mini 80 MB | Pipeline uses an espeak phonemizer (third-party review); direct phoneme input UNVERIFIED | No | Code Apache-2.0; v0.8 weights Apache-2.0 per model cards (secondary); KittenTTS 2 weights: Stellon Labs Community License (not open) | No training code on the repo page | ONNX Runtime | Not documented |
| **Kitten-TTS 2** pico / nano | 7M / 17M | 4 MB / 8.8 MB (int4, per language) | Not stated | Not stated | Stellon Labs Community License | No | Not stated | Not documented |
| **Supertonic** v1 / v3 | 66M (v1) / about 99M (v3) | UNVERIFIED | No: text in | `speed` / steps only; no per-phoneme duration | Code MIT; weights OpenRAIL-M | Page offers a fine-tune prompt for HF Jobs; training code UNVERIFIED | ONNX Runtime | Not documented. One mirror claims the project was discontinued: UNVERIFIED |
| **MeloTTS** | UNVERIFIED | UNVERIFIED | Not checked in this study | - | UNVERIFIED | UNVERIFIED | UNVERIFIED | not researched |
| **FastSpeech2 / LightSpeech small** | UNVERIFIED | UNVERIFIED | Yes (standard design: phoneme ids + external durations from an aligner) | **Yes, by design** | UNVERIFIED | Many open implementations (UNVERIFIED which) | Possible | Needs aligner (MFA) durations |
| **VITS2 / MB-iSTFT-VITS** | MB-iSTFT-VITS paper config; Mini variant 7.21M; another paper reports 34.7M for its own config | UNVERIFIED | Yes (VITS-style symbol input) | No | Apache-2.0 for the original repo (aggregator + HF mirror) | Training scripts in repo (`train_latest.py`); batch 128 in a third-party reproduction | RTF 0.066 on an i7 CPU (paper) | Not documented |
| **Pocket TTS** (Kyutai, Jan 2026) | 100M | UNVERIFIED | No: text in; v4 note says a text-input rewrite of unseen characters | No | Code MIT; weights: conflicting sources (CC BY 4.0 per a community mirror) | Training code probably in repo (PR titles mention a "training recipe"): UNVERIFIED | CPU, ~6x real time on an M4 with 2 cores (Kyutai) | Not documented |
| **Pocket TTS small** (Oct 2026): 18M / 7M / 2M (named `english_18m/7m/2m`) | about 18M / 7M / 1.9M (names + a news article) | UNVERIFIED | Text in (UNVERIFIED) | No | Code MIT; weights not stated, HF card gated | UNVERIFIED | Rust CLI exists | Not documented |
| **NeuTTS Air / Nano** | Air about 0.7B; Nano about 228M | GGUF 190 MB (Nano q2_k) up to 925 MB (f32) | Yes: IPA from espeak-ng goes into the LLM prompt | No | Apache-2.0 / NeuTTS Open License 1.0 (sources disagree) | UNVERIFIED | llama.cpp | Not documented. Far too big for our 30 MB target |
| **Inflect-Micro-v2** (VITS family) | 9,356,513 (Nano: 3,966,721) | 37.5 MB FP32 (Nano 16 MB) | Text in; direct phoneme input not documented | `speed` 0.5-2.0 only | Apache-2.0 (code and weights) | Partial: public adaptation toolkit in `finetune/`; base training pipeline not public | ONNX (duration.onnx + decode.onnx) | one fixed male voice |
| **tiny-voca** | 4,537,291 | ONNX 21.4 MB FP32; GGUF Q4_0 8.7 MB | **Yes**: ONNX graph takes phoneme ids + stress (text to ids is done outside) | Per-token durations are returned; speed scalar only | Apache-2.0 (weights + code) | Not described; trained from scratch on 17.6 h of synthetic (Qwen3-TTS) speech | ONNX / GGUF | 16,018 clips, 17.6 h, 2 voices |
| **TinyTTS** | about 1.6M | ONNX FP16 about 3.4 MB | Likely (G2P and phoneme tables included): UNVERIFIED | No | Apache-2.0 | **Training code not public yet** (TODO unchecked) | ONNX; self-reported 53x real time | one English voice |

### URLs for the table

- Piper repo and status (GPL-3.0, maintainers wanted): https://github.com/OHF-Voice/piper1-gpl
- Piper training doc (warmstart, phoneme_ids, epochs, export): https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/TRAINING.md
- Piper release notes mention a raw-IPA option and vocoder-only restore (search summary): https://github.com/OHF-Voice/piper1-gpl/releases
- Piper base checkpoints: https://huggingface.co/datasets/rhasspy/piper-checkpoints
- Kokoro (model card text via mirrors, "decoder only, no diffusion/encoder release", 1000 A100 h): https://huggingface.co/LoreBoy/Kokoro-82M ; German fine-tune route: https://huggingface.co/Thorsten-Voice/Kokoro ; G2P: https://github.com/hexgrad/misaki
- StyleTTS2: https://github.com/yl4579/StyleTTS2 ; fine-tune anecdote (30 min / 4 h): https://dagshub.com/blog/styletts2/ ; one community fine-tune (4 epochs, lr 1e-4): https://huggingface.co/grahamathf/styletts2-northern-english-ft
- Matcha-TTS wiki on training other data: https://github.com/shivammehta25/Matcha-TTS/wiki/Training-%F0%9F%8D%B5-Matcha%E2%80%90TTS-with-different-dataset-&-languages ; ONNX export: https://www.mintlify.com/shivammehta25/Matcha-TTS/advanced/onnx-export ; phoneme fork ONNX: https://huggingface.co/thewh1teagle/matcha-tts
- KittenTTS: https://github.com/KittenML/KittenTTS
- Supertonic: https://huggingface.co/Supertone/supertonic
- Pocket TTS: https://github.com/kyutai-labs/pocket-tts ; v4.0.0 small English models: https://github.com/kyutai-labs/pocket-tts/releases/tag/v4.0.0 ; 1.9M news article: https://rits.shanghai.nyu.edu/ai/kyutai-shrinks-pocket-tts-to-1-9m-parameters/ ; Kyutai blog (body did not load for me): https://kyutai.org/blog/2026-10-20-pocket-tts-small/
- NeuTTS: https://huggingface.co/neuphonic/neutts-air ; GGUF Nano: https://huggingface.co/hans00/NeuTTS-Air-GGUF
- Inflect-Micro-v2: https://huggingface.co/owensong/Inflect-Micro-v2
- tiny-voca: https://huggingface.co/n4ze3m/tiny-voca
- TinyTTS: https://pypi.org/project/tiny-tts/ and https://github.com/tronghieuit/tiny-tts
- MB-iSTFT-VITS: https://arxiv.org/pdf/2210.15975 and https://github.com/innnky/MB-iSTFT-VITS (original author repo: MasayaKawamura/MB-iSTFT-VITS)

### What I could NOT find (be honest)

- **No source tests a single-phoneme input on any of these models.** Not Piper, not Kokoro, not the 2026 tiny ones. My search for "single phoneme / very short utterance alignment collapse" found only generic MAS and LLM-TTS alignment papers, nothing about one-token inputs.
- So "what happens with a single-phoneme utterance" is **UNVERIFIED for every row**. Likely behaviour from how the architectures work (my reasoning, not a source): VITS-style models learn durations from whole sentences, so a one-token input will often produce a too-short or too-long, vowel-ish or "letter-like" output. That is exactly the problem you saw with Kokoro and others.
- Piper parameter counts, MeloTTS, FastSpeech2/LightSpeech licences: not verified.

### Which rows can take raw phonemes with no text front end

- **Yes, documented:** Piper (`phoneme_ids` / raw phoneme text), tiny-voca (ONNX takes ids + stress), Matcha phoneme fork (IPA), NeuTTS (IPA in prompt), Kokoro (phoneme string through the pipeline).
- **Text only / UNVERIFIED:** Supertonic, Pocket TTS, Inflect (public API is text), KittenTTS.
- **Explicit duration by design:** FastSpeech2-style models. Piper, StyleTTS2, Matcha, tiny-voca predict durations themselves; we can only scale speed. (Matcha ships a script that extracts phoneme alignments, which is useful for data prep: UNVERIFIED how well it works.)

## 2. Simpler routes that are not "a TTS model"

| Route | Needs a trained model? | Good for | Weak for | Notes / evidence |
|---|---|---|---|---|
| (a) **Lookup table of recorded clips** (44 phonemes, several takes, cut, normalise) | No | Perfect fidelity, exact teacher style, zero runtime cost (about 44 short files; size is tiny) | One voice per recording session; no blending; each new voice/accent/language = new recording session | This is the baseline every model must beat. |
| (b) **Human recording + voice conversion** (kNN-VC, Seed-VC, OpenVoice, FreeVC, RVC) | Uses a pretrained VC model, offline, on our GPU server; not shipped to the phone | Many voices from one recording session, then ship only clips | VC models were built for speech. kNN-VC intelligibility drops with short reference audio (https://arxiv.org/pdf/2310.08104v1 is the kNN-VC paper; the "short target" finding came from a search summary: UNVERIFIED which paper). A study of kNN-VC on non-speech found limits far from training data (UNVERIFIED which paper). Seed-VC paper: https://arxiv.org/html/2411.09943v1 . VC may smear stops, whisper fricatives (sss, shh) or blur vowel quality. Licences of kNN-VC / Seed-VC / RVC: UNVERIFIED | Must be tested on isolated sounds; no evidence it works. Cheap to test offline (hours). |
| (c) **Class-conditional generative model** on isolated sounds only: phoneme id + duration + speaker to mel, then small vocoder | Yes, but tiny and easy to train | Fixed sound set, controllable duration, any number of speakers if we have recordings | Needs many isolated recordings per speaker; no blending unless trained on connected speech too | Our design (section 4). No published example found. |
| (d) **Classical synthesis**: Klatt formant, eSpeak-NG, Pink Trombone, VocalTractLab; DDSP source-filter | No (rules); DDSP needs training | eSpeak-NG accepts phoneme mnemonics directly in `[[ ]]` (https://espeak.sourceforge.net/phonemes.html), so a lone phoneme can be requested; zero size; exact duration and pitch control | Robotic. A child learning /r/ or the short vowels from a formant synth may learn a wrong target. I did not confirm eSpeak-NG's licence or lone-phoneme behaviour (UNVERIFIED; I believe GPL, check). Pink Trombone and VocalTractLab licences UNVERIFIED | Good as a **debugging reference and a data source for durations/pitch**, not as the product voice. |

### When is a model actually worth it?

| Need | Model needed? |
|---|---|
| 44 sounds, 1-3 voices, English only | **No.** Record and ship clips. |
| 10+ voices or several accents (UK/US/Pakistani English) | **Maybe.** Try offline VC (b) first. A model (c) only if VC fails on isolated sounds. |
| Blending: c-a-t to "cat", smooth transitions | **Yes**, or a hand-written splice with cross-fade for easy cases. The model must also learn connected speech (section 4). |
| Another language (Urdu next) | **Yes**, or new recordings. A phoneme-id model with a shared symbol table is the main reason to train once. |
| Variable length / stretch a vowel on demand | **Yes** (explicit duration) or time-stretch the clip (cheap, bad for stops). |

## 3. Existing work on isolated phonemes and pronunciation teaching

I searched explicitly. Result: **no paper or open model found that synthesises isolated phonemes for phonics.**

| Item | What it is | Relevance |
|---|---|---|
| Korzekwa et al. 2022, "Computer-assisted Pronunciation Training - Speech synthesis is almost all you need" (https://arxiv.org/abs/2207.00774) | Generates correct and mispronounced synthetic speech with phoneme-to-phoneme, text-to-speech and speech-to-speech conversion | For CAPT training data. The page I read does not say it makes isolated phonemes. |
| Zero-shot TTS "golden speech" for pronunciation scoring (https://web3.arxiv.org/pdf/2409.07151) | Reference speech in learner's voice | Whole words/sentences. |
| Mispronunciation detection with personalised TTS (https://arxiv.org/html/2507.10985v1) | Compares learner audio to TTS clone | Whole utterances. |
| Das and Gutierrez-Osuna, TASLP 2024 (https://psi.engr.tamu.edu/wp-content/uploads/2024/07/anurag-taslp-2024.pdf) | TTS with a mispronunciation detector; speech from non-native phoneme sequences judged more accented and less intelligible | Shows TTS from odd phoneme sequences is weak. |
| GLM-TTS "Phoneme-in" mode (https://arxiv.org/pdf/2512.14291) and CosyVoice 3 mixed phoneme/text (https://arxiv.org/pdf/2505.17589) | Large TTS with phoneme override for ambiguous characters | Not for isolated sounds; too big. |
| Concatenative-synthesis theory (search results; sources: https://core.ac.uk/download/194991538.pdf) | Phoneme units are hard to join because neighbours change each sound (coarticulation); fix = store several allophones | Tells us **blending needs context-aware sounds**, not 44 fixed clips glued together. |
| Phonics teaching sources | Oxford ORA critique (https://ora.ox.ac.uk/objects/uuid:d0ee1b72-84c8-40d8-896b-c7dbf1d001e7/files/rf4752k44r) says synthetic phonics assumes one standard pronunciation; no TTS guidance found on schwa-added vs pure stop sounds | Our spec (pure sounds, short breathy /p/) is a pedagogy decision for a teacher to sign off, not something a paper gives us. |

## 4. Our design (engineering judgement, not from a source)

Everything in this section is a proposal. Numbers are guesses to size the work.

### 4.1 Acoustic representation

- **Mel (80 bins, 22.05 or 24 kHz) + small vocoder.** Vocoder choices:
  - **HiFi-GAN small / iSTFTNet:** safest to export. In an ONNX study (https://arxiv.org/pdf/2506.03554) HiFi-GAN and iSTFTNet stay near 26-28 billion MACs per second of audio.
  - **Vocos (MIT, 13.5M params):** fast in PyTorch, but ONNX export replaces STFT/iSTFT with convolutions: about 47 B MACs/s in that study vs 1.35 B in PyTorch (same paper). A multi-stream Vocos variant cut it to about 4.2 B there. On a phone, Vocos may be slow unless we use the multi-stream form. Phone speed itself is UNVERIFIED (no phone benchmark found).
  - **iSTFT head inside the acoustic model** (MB-iSTFT-VITS style, paper RTF 0.066 on an i7) is the smallest path.
- **Codec tokens:** not recommended. Codec/LLM routes (NeuTTS, Pocket TTS style) are hard to keep under 30 MB and are the ones that drift on odd input.
- Isolated sounds are short (50-500 ms). The vocoder only needs to render under a second. **Pre-render and cache** on device if real-time is a problem: only 44 x a few variants.

### 4.2 Conditioning

- Phoneme id (our own table: 44 English + room for Urdu; ARPAbet or IPA mapped to ids), **duration per phoneme in ms (given, not predicted)**, speaker embedding, accent id, optional "mode" flag: `isolated` vs `in-word`.
- Explicit durations remove the MAS / duration-predictor failure on one-token input. Pitch and energy as optional inputs (FastSpeech2 style) help stops and whispered sounds.

### 4.3 Architecture and loss

- Non-autoregressive FastSpeech2-like encoder-decoder, 2-4 transformer/conv blocks, hidden 128-192. Target a few million parameters. For scale: tiny-voca is 4.5M and 21.4 MB at FP32 (https://huggingface.co/n4ze3m/tiny-voca); TinyTTS 1.6M is about 3.4 MB at FP16 (https://pypi.org/project/tiny-tts/). **Under 30 MB is realistic** after FP16 or int8.
- Loss: L1/L2 mel + duration-given (no duration loss) + optional pitch/energy; vocoder trained or fine-tuned with HiFi-GAN adversarial + feature-matching + multi-resolution STFT losses.
- Add a **short-segment loss weighting** so the first and last frames (stop bursts, onsets) are not averaged away.

### 4.4 Mixing isolated sounds with normal speech

- Data A: normal speech with phoneme alignments from a forced aligner (Montreal Forced Aligner or similar; UNVERIFIED which we use). Gives blending and coarticulation.
- Data B: isolated phonemes we record (teacher), many takes and several voices. Each is a one-phoneme (or one-phoneme + silence) example with `mode=isolated`.
- Data C (optional): short slices cut from data A with the `isolated` flag **off**, so the model learns that "a phoneme cut from a word" is different from "the phoneme said alone". Do not label cut slices as isolated.
- Sampling: oversample B (for example 20-30% of each batch; our guess). Curriculum: stage 1 = A only (get a working acoustic model + vocoder); stage 2 = A+B; stage 3 = fine-tune on B per voice/accent.
- Held-out test: an unseen speaker saying isolated sounds, plus blends c-a-t, s-t-o-p, sh-i-p.

### 4.5 Rough cost (guesses, UNVERIFIED)

- Acoustic model of a few M params on one GB10-class machine: hours to about a day for stage 1. Vocoder fine-tune: about a day. I have no benchmark for the GB10 here; do not plan on this number until the cheapest experiment gives a real throughput.
- Export: PyTorch to ONNX (Piper already has `export_onnx`; for a custom model we write it; FastSpeech2-like graphs with fixed-shape duration expansion export cleanly in principle, but check). Quantise to FP16 for size, int8 only after a listening test (KittenTTS int8 had user-reported problems: https://github.com/KittenML/KittenTTS).

## 5. Fine-tune vs from scratch

| Route | Documented recipe | Minimum data | Known failure modes on very short inputs |
|---|---|---|---|
| **Piper fine-tune** | Yes: `python3 -m piper_tts.train fit ... --model.warmstart_ckpt base.ckpt`; `./build_monotonic_align.sh` first; ONNX via `piper_tts.train.export_onnx` (https://github.com/OHF-Voice/piper1-gpl/blob/main/docs/TRAINING.md). Only `medium` checkpoints work with default settings. Batch 16-64 worked; 8 GB VRAM reported. | No hard minimum. Under about 5 h: about 2,000 epochs. | Doc warns UTMOS (`val_mos`) "does not catch wrong phonemes or prosody": listen. MAS on a one-token target: UNVERIFIED, no source; plausible risk (my reasoning). Vocoder clicks and stop bursts: UNVERIFIED. |
| **Piper from scratch** | Yes, same doc | 15-30 h with about 150+ vocoder passes | Same |
| **StyleTTS2 fine-tune** | Yes: `train_finetune.py --config_path ./Configs/config_ft.yml` (https://github.com/yl4579/StyleTTS2). Needs 24 kHz audio (aligner and pitch extractor pretrained at 24 kHz). Community run: 4 epochs, batch 2, `max_len=100`, SLM loss off on a 12 GB GPU. | Anecdote: 30 min single speaker; 4 h near perfect | Model is large for phone. Good as a **teacher** to make data, not as the shipped model. Also drifts past a few epochs in the one community report. |
| **Matcha-TTS** | Wiki on other data/languages; phoneme fork exists | Not documented | Maintainer says not tested on small data. Fixed ODE step count baked into ONNX. |
| **tiny-voca / Inflect** | Inflect has a partial adaptation toolkit (`finetune/docs/TRAINING.md`); tiny-voca none described | Not documented | Inflect: new voice replaces the built-in speaker; base training not public. |
| **Our own explicit-duration model** | We write it | Our guess: tens of hours of aligned speech + a few hundred isolated clips per voice | Aligner errors at phone edges; plosive bursts blurred by L1 mel loss (mitigate with the loss weights in 4.3). |

## 6. Ranked recommendation

**Plan 0 (ship now, no model):** record the 44 sounds (and a few variants for long/short vowels) with a teacher, cut, loudness-normalise, ship as clips. This is the benchmark for everything else and can go live while the model is explored.

**Plan A (the model we likely want): own small explicit-duration model** (FastSpeech2-style + iSTFT/HiFi-GAN-small vocoder, phoneme ids + given durations + speaker + `isolated` flag), trained on aligned speech + isolated recordings. Why: it avoids the alignment-collapse risk by construction, keeps size under 30 MB, and extends to blending and Urdu by adding symbols. Cost: we build and debug it.

**Plan B (fastest to a working model): fine-tune Piper** from a `medium` checkpoint using `phoneme_ids` input, mixing normal speech and isolated clips (a one-token utterance per clip). Why: only small phoneme-input model with a written recipe and ONNX export. Risks: GPL-3.0 code (check whether that matters for shipping an ONNX model plus our own runtime: legal check needed, UNVERIFIED), no per-phoneme duration control, one-token alignment unknown.

Not recommended: Kokoro (no public full training code per model-card text, 82M), StyleTTS2 as shipped model (size), NeuTTS and Pocket TTS (LLM-ish, text-in, too big or unknown), Supertonic (text-in, OpenRAIL-M, possibly discontinued: UNVERIFIED), KittenTTS 2 (non-open weights).

### Cheapest experiment (1-2 days), decides A vs B

Day 1:
1. Record or pick 44 reference isolated sounds by one teacher (about 5 takes each) - this is also Plan 0.
2. **Piper test:** take a `medium` checkpoint, fine-tune with `phoneme_ids` on a small normal-speech set + the isolated clips as one-token utterances. Then feed a single phoneme id and listen. Record: does it produce a clean sound of the right length? Does the training loss / alignment look sane for 1-token items? This directly tests the MAS worry.
3. **VC test (offline, parallel):** run kNN-VC and Seed-VC on the recorded clips into 2 other voices. Listen for smeared stops (/p/, /t/, /k/), lost fricatives (/s/, /sh/), vowel drift.

Day 2:
4. Quick-and-dirty explicit-duration baseline: reuse a FastSpeech2-style open implementation (pick one; UNVERIFIED which licence) on the same data, vocoder = pretrained HiFi-GAN. Check: right vowel, right length, no clicks on stops.
5. Score blind with a teacher or a haiku-critic plus a letter-name detector (ASR says "ess" or "ay" = fail), and 4-5 blends (cat, ship, stop).

Decision rule (ours): if Piper gives clean one-token sounds, ship Plan B first and keep A for Urdu/accents. If Piper fails on 1-token but the duration-given baseline passes, go Plan A. If VC works on isolated sounds, new voices need no model at all and the model is only for blending and Urdu.

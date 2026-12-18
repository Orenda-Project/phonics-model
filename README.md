# phonics-model

> **Research preview. Not for commercial use.** The models trained in this project (speaker and listener, published at https://huggingface.co/oyekamal/phonics-models) were trained partly on non-commercial or unclear-licence data. Nobody has approved their sound by ear, and their scores are machine scores. Do not use them in a commercial product. The code, plans and notes in this repo contain no audio and no model weights.
>
> **Licence of each part**
>
> | Part | Licence or status |
> |---|---|
> | Code, plans, notes, manifests in this repo | No licence file yet: all rights reserved until one is added. Read, cite and reproduce the method; ask before reusing the code. |
> | Piper / VITS training code and the alba base checkpoint | Piper training code GPL-3.0; base checkpoint MIT (rhasspy/piper-checkpoints); its data is CC BY 4.0 (Alba corpus, Hi-Fi TTS) |
> | CSTR VCTK, LibriTTS-R, Hi-Fi TTS | CC BY 4.0 (attribution required) |
> | Common Phone, Common Voice Urdu, NNCES children | CC0 |
> | L2-ARCTIC | CC BY-NC (non-commercial) |
> | Hindi-speaker letter names | CC BY-NC-SA (non-commercial) |
> | Kaggle phoneme sound collection | GPL-3.0, origin unknown |
> | Early-literacy screening set | Licence doubtful |
> | ReadingCraft audio, teacher clips, YouTube harvest clips | Rights reserved or standard YouTube licence: used for private research training and comparison only. No such audio is in this repo or on Hugging Face. |
> | Model weights (`oyekamal/phonics-models`) | Research preview. Because they saw the NC, GPL and rights-reserved sets above, treat them as non-commercial. A shippable model must be retrained on clean-tier data only. |
>
> Per-round detail on which data each model saw is in [RUNLOG.md](RUNLOG.md) and `round2/*/DATA.md`. Parts of the text below are from the early planning stage and are out of date; RUNLOG.md is current.

A plan to train a small model of our own that says English phonics sounds the way a phonics teacher does: the pure sound, never the letter name. It must be tiny enough to run offline in the browser and on low-end Android. English comes first, then Urdu.

**Status: research and plan only. Nothing is recorded or trained yet, and nobody has listened to any model output.**

## Two models

1. **Speaker:** says each phonics sound correctly (PLAN sections 6 to 9).
2. **Listener:** hears a child say a sound and says if it was correct (PLAN section 13).

## Why

No existing TTS we tried gave correct isolated phonics sounds. In three teacher reviews, letter names, lead-ins, added vowels and wrong lengths kept coming back. The best mix of TTS models reached 34 of 46 sounds approved in review 3.

## Headline findings

1. **We found no open dataset of isolated phonics sounds.** We searched Hugging Face, Zenodo and the web (shallow searches); Kaggle was not searched. A miss is possible. Until a Kaggle check says otherwise, we plan to record our own.
2. **We found no test of a small TTS on a single-phoneme input.** Our search found nothing on whether Piper, Kokoro or the 2026 tiny models can say one sound alone. An experiment (E0, about 3 days, a guess) tests it.
3. **For the 44 fixed sounds in a recorded voice, clips win** (research 02: one voice; two voices is our extension of that). The model is for four jobs clips cannot do: new voices and accents, blending (c-a-t into cat), sounds of any length, and Urdu. Plan 0 (ship teacher clips) is the baseline every model must beat.
4. **The teacher's rulings define "correct".** Stops 0.4-0.5 s with a short breathy release. Continuants 0.65-0.8 s, not 1-1.5 s. v and z are a pure buzz. h is breath only. Never the letter name, no lead-in.
5. **Open CC BY and CC0 speech (VCTK, LibriTTS-R, Hi-Fi TTS, Common Phone, Common Voice Urdu) is for pretraining and blending only.** A phone cut from joined speech is not a teacher's sound.
6. **ReadingCraft and most phonetics archives are off-limits for training.** ReadingCraft is treated as copyrighted (Kamal's instruction; its terms were not read). It is used only for private comparison listening by reviewers. It is never played to the people who record, and never used for training.
7. **Two model routes plus a side route.** Plan A: our own small model where we give the length of each sound. Plan B: a Piper fine-tune on phoneme ids (fastest; code is GPL-3.0). Side route: voice conversion of teacher clips. We think under 30 MB is possible (our judgement, not a source): tiny-voca is 4.5 M params and 21.4 MB at FP32, and our own Plan A design is about 3.6 M params, about 7 MB at FP16.
8. **Machines can reject a sound but cannot approve one.** Our best machine judge reached 58% top-1 on child phone audio, and Whisper only catches letter names and real words. The real gate is a blind review by the teacher with at least two listeners.

## Resume

Read [RUNLOG.md](RUNLOG.md) first, then [CHECKLIST.md](CHECKLIST.md).

## Files

- [PLAN.md](PLAN.md): the build plan. Data protocol, model specs, the E0 experiment and its decision rule, evaluation, milestones M0-M10, risks, licences.
- [research/01-data.md](research/01-data.md): where the data comes from, and licences.
- [research/02-models.md](research/02-models.md): which model or method, sizes, recipes.
- [research/04-video-harvest-route.md](research/04-video-harvest-route.md): harvesting phonics videos as data, with clean and research tiers.
- [research/03-eval-and-evidence.md](research/03-eval-and-evidence.md): teacher rulings, assets we own, dead methods, gates, review protocol, definition of done.

## Next step

M0 in PLAN.md: set up the repo and spark, check the licences, and calibrate the automatic gates on human clips. Then M1: record the teacher and ship Plan 0.

# phonics-model


> **2026-12-22: human cut-out sounds released.** The 47 sounds in the [Phonics lab](https://orenda-project.github.io/tinkering-rnd/phonics-lab/) now play human recordings: 45 are cut from real VCTK speech (CC BY 4.0, no speech model touched the audio), and `cons-r` and `r-or` stay the older model takes because the blind judge rated their cut-outs worse. The 45 human sounds are a public dataset, [oyekamal/phonics-sounds](https://huggingface.co/datasets/oyekamal/phonics-sounds). Credits per sound (VCTK speaker, recording, word, lengthening): [release/sounds/CREDITS.md](release/sounds/CREDITS.md); machine-readable source of each take: [release/sounds/takes.json](release/sounds/takes.json). The speaker model is now labelled experimental in the lab.
> **2026-12-23: clean listener released.** r4c (3 MB, replaced r4b on 2026-12-25) is trained only on licence-checked adult data (VCTK, Common Phone, L2-ARCTIC), no child speech: https://huggingface.co/oyekamal/phonics-listener-clean , weights also in [exports/clean_listener_r4c/](exports/clean_listener_r4c/). Licence CC BY-NC 4.0. It is weaker than td5b (37.5% vs 85% of correct sounds accepted on T2 at about 4.5% wrong accepted; short vowels are the main gap).
>
> **2026-12-21: the listener is temporarily private.** We found that the released listener (td5b) and the history repo were trained partly on children's speech and other data we cannot release. `oyekamal/phonics-listener` and `oyekamal/phonics-models` are private until a clean retrain (adult, licence-checked data only) is ready. The speaker is still at https://huggingface.co/oyekamal/phonics-speaker and the demo at https://orenda-project.github.io/tinkering-rnd/phonics-lab/ . Lineage report: research/2026-12-21-td5b-data-lineage.md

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

## What it is

A tiny model that says the pure English phonics sounds ("mmm", not "em") and a tiny listener that checks them. Both run in a browser, offline. The models are on Hugging Face; this repo holds the plans, scripts and logs used to train them. We couldn't find an open model that says or judges isolated phonics sounds.

- **Live demo:** https://orenda-project.github.io/tinkering-rnd/phonics-lab/
- **Models (Hugging Face):** speaker https://huggingface.co/oyekamal/phonics-speaker ; clean listener https://huggingface.co/oyekamal/phonics-listener-clean ; the old listener (td5b) and history repo stay private (see note above)
- **Write-up:** https://orenda-project.github.io/tinkering-rnd/posts/phonics-own-tiny-models/

## Quickstart

Speaker (says a sound) then listener (checks it). Needs Python with `onnxruntime numpy soundfile huggingface_hub`.

```bash
pip install onnxruntime numpy soundfile huggingface_hub
python -c "from huggingface_hub import hf_hub_download as g; [g('oyekamal/phonics-models','latest/speaker/'+f,local_dir='.') for f in ['say.py','speaker.onnx','sounds.json','takes.json']]"
python -c "from huggingface_hub import hf_hub_download as g; [g('oyekamal/phonics-models','latest/listener/'+f,local_dir='.') for f in ['check.py','scorer.py','listener_v4_features.py','listener_td5b_tiny_3mb.onnx','thresholds.json','sids.json']]"
python latest/speaker/say.py m m.wav       # writes "mmm"
python latest/listener/check.py m.wav m    # prints correct, not sure or wrong
```

## Results (machine scores only; nobody has approved the sounds by ear)

| Model | Score | Notes |
|---|---|---|
| Speaker Yg9_250 (Piper-medium VITS, voice vctk_p228, 77 MB) | extra vowel heard in 75 of 153 test takes (lower is better); m/n/sh/l/y wrong in 18 of 45; ruler 0.570 (higher is better; Y11_500 had 77, 20 and 0.577, so the ruler went down slightly) | weak sounds: l, y, ng, r, w, qu, zh, quiet th |
| Listener td5b (3 MB, replaced X1 on 2026-12-20) | 53% of correct sounds accepted, 9% of wrong ones accepted (clean web test T1c; X1 was 57/9). On the larger held-out test (51 speakers) 78.1% accepted at 10% wrong accepted (X1 68.0%); real added-vowel clips accepted 0% (X1 59%) | clean phone-quality set (442 clips, 41 speakers): 58.4% vs X1 53.2%, +5.2 [+1.9, +8.3]; consonants +26, vowels -2.8. Weaknesses: about twice X1's neighbouring-sound wrong accepts on children's clips at the shipped thresholds (15-18% vs 8%); the phone test is simulated; the 80/10 target was not met |

Never use the listener alone to tell a child "wrong".

## Findings from the weekend gauntlet (2026-12-19 to 12-21)

Every result below was checked by a separate critic agent against a fixed bar. These are machine scores; no child has been tested.

- **Listener, what worked:** the teacher model was retrained with "added vowel" wrong examples cut from real phone recordings (teacher tf5). Every 3 MB student distilled from it got much better at rejecting "muh" for "mmm": held-out test 68.0 → 76–78, real "muh" clips accepted 59% → 0%. The best student, **td5b**, is the release.
- **Listener, what did not beat td5b:** students trained with phone-channel correct clips and phone-ised children's clips (td6 family), weight averages ("model soups") of td5b with them, and short fine-tunes of td5b (f12). They all cut children's near-miss wrong accepts (15% → 11–13%), but each lost 1.5–3 points of clean or consonant accept. It is a trade-off, not a free win.
- **Speaker training has plateaued:** 92 training runs and about 480 scored checkpoints from Friday to Sunday found nothing better than Yg9_250.
- **The speaker sounds robotic (a listener's ear, 2026-12-21).** The 47 stored takes were picked to avoid an added vowel using flat settings: noise_w 0, noise_scale 0.2 for 20 sounds, and durations squeezed to a target length. Nothing in the picking rewarded natural sound. A naturalness pass is in progress.
- **Better takes exist but are not released yet:**
  - Re-picking takes with the stronger teacher improved 6 sounds: r, s, quiet th, voiced th, long i and r-air.
  - A short targeted fine-tune on clean human clips fixed zh, ng, voiced th, p and w by a blind judge; zh was recognised 3% → 56% of the time.
  - Both wait for a human listening check.
- **Still not ready:** quiet th, g, l, y, and the vowel tail on s.
- **Biggest missing piece:** real phone recordings of the 47 sounds from adults and, with consent, children. Simulated phone audio was the limiting test for both models.

## How to retrain

- Speaker: `round2/speaker_r10/` (data in `DATA.md`, results in `RESULTS.md`). Key scripts in `round2/speaker_r10/scripts/`: `build_iso10.py` (isolated-sound data), `bake10.py` and `bake_best.sh` (pick the best take per sound), `fixnoise10.py` (the fixed-noise export), `speaker_auto.py` and `queue_overnight.py` (the training chain).
- Listener: `round2/listener_v9/` (`scripts/build9.py`, `train_tiny9.py`, `train_tiny10.py`, `pick9.py` picks the winner). The tiny model is distilled from the big listener in `round2/listener_v7/`.
- Critics (the machine judges that gate every round): `critic/` (`train_critic.py`, `score.py`, `REPORT.md`).
- Log of every round: [RUNLOG.md](RUNLOG.md).

## Related

- Live demo: https://orenda-project.github.io/tinkering-rnd/phonics-lab/
- Models page: https://orenda-project.github.io/tinkering-rnd/phonics-models/
- Write-up: https://orenda-project.github.io/tinkering-rnd/posts/phonics-own-tiny-models/
- Earlier TTS comparison (13 models): https://orenda-project.github.io/tinkering-rnd/posts/phonics-voices-13-models/
- GitHub: [phonics-model](https://github.com/Orenda-Project/phonics-model), [phonics-lab](https://github.com/Orenda-Project/phonics-lab) (the browser demo), [phonics-studio](https://github.com/Orenda-Project/phonics-studio) (the earlier tool that compared 13 TTS models)
- Hugging Face: [oyekamal/phonics-models](https://huggingface.co/oyekamal/phonics-models)

## Original plan (early stage, partly out of date)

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
6. **ReadingCraft and most phonetics archives are off-limits for training.** ReadingCraft is treated as copyrighted (the owner's instruction; its terms were not read). It is used only for private comparison listening by reviewers. It is never played to the people who record, and never used for training.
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

M0 in PLAN.md: set up the repo and the training server, check the licences, and calibrate the automatic gates on human clips. Then M1: record the teacher and ship Plan 0.

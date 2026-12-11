# Round 1: fine-tune Piper so one phoneme says the isolated phonics sound

Date 2026-12-11. All data is tier=research (internal only, never shipped). **Nobody has listened to any output of the round 1 models. The numbers below come from a weak machine critic and simple signal checks. No sound is called correct.** The listening page is `round1/listen/index.html` (gitignored).

## 1. Data used

| item | value |
|---|---|
| sources | webharvest (227 clips, 12 speaker labels) + refdata main (41 human teacher takes, 47 reference-course clips) = 315 clips, all 47 sounds. Not used: harvest/ (YouTube), unreviewed synth, known_wrong. |
| held-out validation | 47 clips, one per sound, never trained on, never converted. 46 are from the Read Naturally set, 1 (zh) from Wikimedia. Because of this the critic could not see them either (critic v2 was trained without them). |
| training clips before voice conversion | 268 |
| target voice | the owner's "Alice" reference (`~/kamal/vc-phon/alice_ref.wav`, found in his voice-conversion folder; copied, not changed) |
| conversion | Seed-VC plain (22 kHz, 30 steps, auto F0 adjust, seed 1, 0.15 s silence pad each side) for 245 clips. Seed-VC **f0 44k** for the 23 clips of v, z, zh and voiced th (see section 2). The owner's Seed-VC code and models were copied into `round1/seedvc/`; his venv and ffmpeg were only used. |
| after conversion and filtering (run A) | **244 clips, 3.0 minutes, 47 sounds** (min 1 clip for voiced th, 2 for long a/i/o). 3 test + 12 validation clips were also split off by Piper itself, so Piper trained on about 229. |
| run B (ablation, no conversion) | 45 unconverted clips of one source and one voice (PolyU, British, 45 sounds), 0.4 min |

Post-processing: crop each converted clip to its source length (so the added tail and the Seed-VC start click are gone: the crop never starts before 0.13 s, the real sound starts at 0.15 s), 5 ms fade in, 20 ms fade out, peak 0.9, 22050 Hz mono 16-bit. Alignment is by envelope cross-correlation with the source (mean correlation 0.94, mean lag +0.005 s). Note: in my runs the raw output was source length plus my 0.3 s of padding, not 0.1 s longer; cropping to source length removes it either way.

## 2. What I did about the voice-conversion review findings (they arrived after plain conversion and a first training start)

1. Voiced fricatives: the first training start used plain Seed-VC for v, z, zh, voiced th. I **stopped that training, discarded it (about 16 GB deleted), re-converted those 23 clips with Seed-VC f0 44k, and retrained both runs**. Everything below is from the retrained runs.
2. Start click: cut (see above). I did not see a stop burst eaten: the crop starts at the aligned sound, and `vc_post_report.json` shows the envelope correlation to the source (min 0.58).
3. Stops longer after conversion: every clip is cut to its source length, which trims stops back.
4. Drift filter (`scripts/prep_data.py`): compared each converted clip with its source (voiced fraction by Praat pitch, centre of gravity for fricatives and h, loud-part length, envelope correlation). Dropped **24 of 268** (voiced fraction change over 0.4, COG ratio outside 0.5 to 2, loud part ratio outside 0.7 to 1.4, or envelope correlation under 0.6). The list with reasons is in `data_meta/vc_post_report.json`. Several source measures are noisy at 0.2 s, so some drops may be fair clips. A sound is never emptied.

## 3. Training

Commands (`scripts/train_run.sh`, same flags and workarounds as e0-mech: `--data.dataset_type phoneme_ids`, `--data.trim_silence false`, UTMOS/SpeechMOS cache pre-seeded in `round1/torch-home`):

```
bash scripts/train_run.sh A data/metadata_A.csv data/wavs_A/ 0.05 6000 8 1e-4 5e-5   # run A: converted data
bash scripts/train_run.sh B data/metadata_B.csv data/wavs_B/ 0.07 4000 4 1e-4 5e-5   # run B: unconverted PolyU only
```
Both warm-start from the alba-medium checkpoint. Ids are `1 0 <id> 0 2` (multi-symbol sounds split into code points as in the probe; aw-au and r-or have identical input because both are /ɔː/).

My choices: batch 8 (A) and 4 (B) because the sets are tiny (about 30 and 10 steps per epoch). Learning rates 1e-4 (generator) and 5e-5 (discriminator), half of Piper's defaults, constant (`lr_decay 1.0`): fine-tuning a tiny set, enough to move the model but slower to overfit. A saves a weights-only checkpoint every 250 trainer steps (all kept, about 280 MB each); steps count both optimizers, so 6000 steps is 3000 batches (about 94 epochs). Piper needs at least 1 test example (`val_mos` is computed on them) so 3 clips plus 5% validation were taken from the training CSV. An earlier start with 0 test clips crashed at the first validation (`val_mos` missing); fixed.

Loss summary, run A (means per 500 batches, TensorBoard x axis is batches):

| batches | loss_g | loss_d | mel | duration | kl |
|---|---|---|---|---|---|
| 0-500 | 57.2 | 4.05 | 0.604 | 3.32 | 5.62 |
| 500-1000 | 48.8 | 2.95 | 0.531 | 3.10 | 3.83 |
| 1000-1500 | 46.3 | 2.76 | 0.510 | 2.97 | 3.49 |
| 1500-2000 | 44.6 | 2.64 | 0.494 | 2.87 | 3.35 |
| 2000-2500 | 43.5 | 2.52 | 0.483 | 2.79 | 3.27 |
| 2500-3000 | 42.9 | 2.44 | 0.474 | 2.71 | 3.19 |

Training losses fall steadily. Piper's own validation (12 clips, every 10 epochs) is flat and noisy: val_mel 0.58 to 0.50, val_dur 3.4 to 3.2 (no clear trend), UTMOS val_mos 1.4 to 2.0 (lowest after the start). So the model fits the training clips more and more while held-out numbers barely move, the usual overfit sign. Run B started unstable (loss_d 2800 in the first batches while the new discriminator settled) and ended at loss_g about 70 (mel 0.70), clearly worse fit than A.

## 4. Critic v2 (`critic_v2/`, the old `critic/model*` was not touched)

`train_critic.py` over webharvest + refdata (268 clips, the 47 validation clips excluded, 14 speaker labels, reference-course label renamed so it does not collide with Read Naturally), leave-one-speaker-out selection over 32 configs. Selected: wav2vec2-base layer 4 + gate features + logistic regression. **Held-out-speaker accuracy: top-1 0.31, top-3 0.45** (268 test clips over 13 folds, chance about 2%). Per speaker it ranges from 0.00 to 0.50 (teacher 0.37, course voice 0.40, PolyU 0.40, the GitHub sets 0.26 and 0.00). The old critic scored 0.31 on 64 clips. It is a progress meter and rejects nothing reliably.

Comparison (`compare.py`, blind, 47 sounds, validation clips as REAL; one set is 47 clips so one standard error is about 7 points of top-1):

| set | top-1 | top-3 | mean p(intended) | cos distance |
|---|---|---|---|---|
| real held-out clips | 0.43 | 0.74 | 0.345 | 0.125 |
| untuned Piper, ls 1.0 / per-class length | 0.04 / 0.02 | 0.11 / 0.13 | 0.050 / 0.027 | 0.198 / 0.187 |
| **round 1 A, step 5500, per-class length (picked)** | **0.34** | **0.66** | **0.227** | 0.136 |
| round 1 A, step 5500, ls 1.0 | 0.36 | 0.66 | 0.267 | 0.135 |
| A, step 250 (start) | 0.11 / 0.15 | 0.28 / 0.30 | 0.08 / 0.13 | 0.17 |
| B (unconverted PolyU only), step 4000, ls 1.0 / per-class | 0.47 / 0.40 | 0.72 / 0.66 | 0.339 / 0.339 | 0.142 / 0.148 |

Per-checkpoint table for every checkpoint of both runs (critic, cosine distance, gates): `scores_table.md`. Reading it: A rises from step 250 to about step 3000 and then sits in a noisy plateau (top-1 0.26 to 0.40 between steps 3250 and 6000). There is no sign that early stopping is needed in this range.

**Run B caution:** the critic scores B as well as or better than A. The critic was trained with the PolyU speaker's real clips, so B (same voice, no conversion) is flattered. Do not read B as better. Also, A's critic score is a measurement of "looks like the training clips to wav2vec2", not of sound.

## 5. Picking the checkpoint

Rule: among the plateau checkpoints, the best sum of critic top-1 + top-3 + mean p + share of clips in the length band. **Pick: run A, step 5500, per-class length scale** (top-1 0.34, top-3 0.66, length gate 23 of 47, 3 clips pass all gates). The differences between steps 3250 to 6000 are inside the noise, so the pick is weak; the checkpoint choice has to be made by listening. Per-class length scales used at step 5500: stops 1.34, stop-like 0.81, combo 0.60 (floor), continuants 1.06, voiced fricatives 0.77, h 0.60 (floor), vowels 1.30 (the base model's natural lengths vary a lot inside a class, so one scale per class lands only about half in the band).

Gates (`eval/gates.py`, 47 sounds): untuned 0 clips pass all gates; round 1 A step 5500 3 (per-class length) and 0 (ls 1.0); real held-out clips 9 (the gates are strict, and their length bands are guesses). Round 1 vs untuned: lead silence fails 1 vs 14, "active RMS" (too quiet) 10 vs 47, "one segment" fails 1 vs 16. Round 1 still fails "voiced" on 13 of 47 and "release short" on 9 of 12 stops.

Per-sound table for the picked checkpoint (length, critic result, real and untuned p, failed gates): `best_per_sound.md`. The 10 worst by critic p(intended) minus failed gates: **cons-v** (rank 47 of 47), **digraph-th-voiced**, **short-oo**, **stop-t**, **stop-d**, **stop-p**, **short-e**, **cons-z**, **long-oo**, **schwa**. The same sounds were also weak or tiny in the data (v, z and voiced th have 4 to 6 clips; voiced th 1 clip after filtering). Stops are cut or too long (t 0.81 s, d 0.78 s, k 0.82 s vs a 0.4 to 0.5 s target); b and g come out 0.22 s. Sounds the critic likes: s (0.91), ch (0.83), j (0.76), r-ar (0.88), r-er (0.61).

## 6. Ordinary words (report only)

Ten words (cat, ship, moon, dog, sun, rain, bird, thin, jam, queen) from espeak ids at length 1.0. The base voice, read by Whisper base: 4 of 10 heard as the word. Round 1 A: **step 250 1 of 10, step 2000 0, step 5500 1, step 6000 0**; B step 4000: 0. Several outputs are long (bird 1.6 s, jam 1.5 s at step 5500) and one was transcribed as a long drawn-out "Jiiin...". **Normal speech did not survive** (Whisper is a weak judge, but the drop from 4 to about 0 is large). So this model is only for the isolated sound, which is what the plan needs, but it cannot double as a normal voice. Listen to `synth/A/stepN/words/` on spark.

## 7. Outputs

- On spark `~/kamal/phonics-model/round1/` (18 GB, under 30 GB, nothing pruned except my own aborted first run and Piper's default full checkpoints): `data/` (converted clips, CSVs, manifests), `runs/A`, `runs/B` (all weights-only checkpoints), `exports/A/stepN.onnx` (24) and `exports/B/` (16), each with its `.onnx.json`; `synth/` (47 sounds x 2 lengths + 10 words per checkpoint, plus untuned); `scores/`; `critic_v2/`; `seedvc/` copy. Exported ONNX size: **63.5 MB** each (base voice 63.2 MB). No audio or checkpoints are in git.
- Scripts here: `scripts/` (make_manifest, vc_convert, vc_convert_f0, prep_data, check_vc, train_run, export_all, synth_all, word_ids, words_check, gates_run, score_all, critic_v2_train, summarize, report_best, losses, build_listen, ids.json).
- Listening page: `round1/listen/index.html`, 47 rows, 3 buttons each (real clip: PolyU website clip or the teacher's Q and X clips; untuned model at the nearest length; round 1 step 5500), all made equally loud (ffmpeg loudnorm -20 LUFS), buttons 44 px and above, visible focus. Reference-course audio is not on the page.

## 8. What I would change next

1. **Have the owner listen first** to the page and mark which sounds are right; the critic cannot do this. Then choose the checkpoint by ear.
2. Fix duration at the source: train on clips cut to the target length (stops 0.4 to 0.5 s, continuants 0.65 to 0.8 s) or add a per-sound duration, instead of a class scale that misses half the sounds.
3. More and cleaner data for v, z, th (voiced), zh, long vowels and diphthongs (2 to 6 clips each); a drop-in is more teacher takes through the same voice conversion.
4. Mix in a little ordinary speech (a few hundred base-voice sentences) so words survive, or keep a separate isolated-sound voice.
5. A better test than the critic: a phone recogniser (wav2vec2 espeak) plus 12 listening clips per class. Fix the critic's speaker mix (run B showed it favours the voice it trained on).
6. If time allows, a second seed and an early-stop sweep at 250-step intervals between 750 and 3000 with a larger validation set.

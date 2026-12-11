# critic: sound-ID classifier (Task B)

Written 2026-12-11. The critic is a REJECTOR and a progress meter. It never approves a clip: a clip it likes can still sound wrong, and a human decides. Everything below is a **smoke test on today's data (2 real speakers)**, not a measured accuracy.

Code (this folder, also copied to `~/kamal/phonics-model/critic/` on spark; models and caches stay on spark):
`features.py` (embeddings + gate measurements), `critic_lib.py`, `train_critic.py`, `score.py`, `compare.py`, `separation.py` (AUC and sign test on a compare run), `_paths.py`. Results copied to `results/`. Spark env: `.venv-a` plus `transformers 5.27` and `faster-whisper 1.2.1` installed into it; `HF_HOME=critic/hf_home`; GPU use is a few hundred MB (WavLM-base).

## How it works

- **Clip prep:** mono 16 kHz, peak-normalised, silence trimmed (-40 dB from peak, 30 ms margin), padded to at least 0.3 s.
- **Features:** frozen WavLM-base-plus or wav2vec2-base, mean and std over time at one hidden layer (1536 numbers); optionally plus 11 gate-style numbers (duration, RMS, peak, voiced fraction, HNR, voiced share of the tail, spectral centroid, flatness, low-band share, zero-crossing rate; from `eval/gates.py` `measure()` plus a few spectral ones).
- **Classifier:** standardiser + logistic regression or a 256-unit MLP, one class per sound id seen in training (46 today; `aw-au` has no real clip so it cannot be scored).
- **Augmentation:** with 1 to 3 clips per sound, training clips of sounds with fewer than 12 clips get 6 augmented copies (pitch +-2.5 semitones, speed 0.9-1.1, noise 25-40 dB SNR). Augmented rows reuse the original clip's gate features. With harvested data (more than 12 clips per sound) this switches itself off (`--aug-max-per-sid`).
- **Selection:** leave-one-speaker-out (LOSO). For each speaker, train on all others, test on that speaker's clean clips. Grid: 2 encoders x layers 4/6/8/10 x gates on/off x LR/MLP = 32 configs. Pick the best top-1, ties by top-3.
- **Letter-name flag:** `eval/gates.py` `asr_letter_name` (Whisper base.en via faster-whisper, CPU int8; a heard letter name or dictionary word = True; nothing heard = None; not applicable to long-a/e/i/o/oo).
- **Cosine distance:** 1 - cosine to the nearest real training clip of the intended sound, same layer, the clip itself excluded.

Training data excludes `known_wrong` / `unreviewed` / `rejected` rows by default. The ReadingCraft clips are in the training set of a critic that stays on spark (research 03 says "do not train on it or ship it"; this model is internal and never shipped, but if that rule is meant to cover internal critics, run with `--exclude-source readingcraft`).

## Commands

```
cd ~/kamal/phonics-model/critic && source ../.venv-a/bin/activate && export HF_HOME=$PWD/hf_home
python train_critic.py --manifests ../refdata/manifest.jsonl --out model_all           # selects the config, saves model + cv.json
python score.py   --model model_all --clips DIR_or_manifest.jsonl [--out scores.jsonl]  # folder files must be named <sid>_*.wav
python compare.py --model M --real held_out_real.jsonl --gen NAME=dir_or_manifest [--gen NAME2=...] --out report/
python separation.py report/                                                            # AUC + bootstrap + sign test
```

## The gauntlet metric (`compare.py`)

Input: a model, a set of HELD-OUT real clips (speakers and clips the model was not trained on) and one or more generated or negative sets for the same sounds. All sets are pooled, shuffled and scored in one call, so the classifier never knows which set is ours. Output, restricted to sounds the model knows and that appear in every set: (1) top-1 and top-3 of the intended sound per set and per sound; (2) per sound, gap = mean p(intended | real) - mean p(intended | generated), listed worst first (generated recognised worse than real); (3) letter-name count per set; plus mean cosine distance. "Good" means generated is not distinguishable from real by this critic (gap near 0, top-1 near real's). That is necessary, not sufficient.

## Leave-one-speaker-out result (selection run, `results/cv_all.json`)

Two speakers, so two folds: train on the course voice and test on the teacher (41 clips, 46 classes), and train on the teacher and test on the course voice (23 clips, 23 classes). Chance is 2% and 4%.

- All 32 configs: top-1 0.125 to 0.312, top-3 0.27 to 0.56 (n = 64 test clips). Means: WavLM 0.245 vs wav2vec2 0.192; LR 0.235 vs MLP 0.202; gate features on 0.229 vs off 0.208; layers 4/6/8/10: 0.201 / 0.225 / 0.221 / 0.229.
- Selected: WavLM layer 10 + gate features + MLP, top-1 0.312, top-3 0.547 (teacher test 0.244 / 0.488, course-voice test 0.435 / 0.652). WavLM layer 8 + gates + LR ties on top-1 (0.312). With 64 test clips and 2 folds these configs are not separable: do not read the choice as meaningful. The gate features and WavLM edge is a hint only.
- The selection and the sanity run below use the same two speakers, so the numbers are slightly optimistic.

## Sanity run: real vs untuned Piper vs Jugnu

Setup A (`results/report_rc_to_human`): model trained on the course voice only (46 sounds), real = the 41 teacher takes (held-out speaker). Setup B (`results/report_human_to_rc`): model trained on the teacher only (23 sounds), real = the course-voice clips. Untuned Piper = `probe/piper-untuned/*_ls1.5.wav` (47 clips, one per sound). Jugnu = the 23 `known_wrong` clips. Compared on the 22 sounds present in every set.

| set | A: top-1 | A: top-3 | A: mean p(intended) | B: top-1 | B: top-3 | B: mean p(intended) |
|---|---|---|---|---|---|---|
| real, held-out speaker | 0.231 (n 39) | 0.462 | 0.181 | 0.409 (n 22) | 0.636 | 0.372 |
| untuned Piper | 0.045 (n 22) | 0.182 | 0.045 | 0.091 | 0.227 | 0.074 |
| Jugnu (known wrong) | 0.091 | 0.182 | 0.063 | 0.136 | 0.273 | 0.144 |

Separation of real from each set (`separation.py`; AUC 0.5 = cannot tell; bootstrap over sounds):

| real vs | A: AUC p(intended) [95%] | A: AUC cos dist | A: sounds real better / set better, sign p | B: AUC p(intended) [95%] | B: AUC cos dist | B: sounds real better / set better, sign p |
|---|---|---|---|---|---|---|
| untuned Piper | 0.76 [0.64, 0.87] | 0.79 [0.69, 0.90] | 17 / 5, p 0.009 | 0.70 [0.51, 0.86] | 0.61 [0.42, 0.77] | 15 / 7, p 0.067 |
| Jugnu | 0.65 [0.48, 0.80] | 0.70 [0.58, 0.83] | 16 / 6, p 0.026 | 0.65 [0.51, 0.79] | 0.61 [0.47, 0.74] | 12 / 10, p 0.42 |

Worst sounds (generated recognised worse than real), both setups agree on: `cons-w`, `stop-g`, `extra-x`, `stop-d`/`stop-ck` (B), `short-a`/`short-o` (A). Full lists are in `compare.json`. The probe is recognised better than real on `cons-f` (B: 0.97 vs 0.04) and `stop-d` (A): with one clip per sound these are single-clip flukes, not findings.

**Letter-name flag: useless as it stands.** Whisper flagged 33 of 33 Piper clips, but also 27 of 39 real teacher clips (A) and 24 of 40 real course clips (B), and 13-14 of 23 Jugnu. That is the known over-rejection of `gates.py` gate 10 (see `eval/GATES-REPORT.md`): the dictionary-word half fires on real clips and on clips with two utterances. It cannot separate anything until it is recalibrated.

## Does the critic separate untuned Piper from real? Partly, and not well enough to trust

Direction is right in every comparison: top-1 4.5% vs 23% (A) and 9% vs 41% (B); mean p(intended) 0.045 vs 0.181 and 0.074 vs 0.372. But the evidence is thin: AUCs of 0.70 to 0.79, the lower bound of the interval is 0.51 to 0.64, setup B is not significant at 5% (sign test p 0.067), cosine distance separates only in A, and the real clips themselves are recognised only 23% / 41% of the time. **Jugnu, which is known wrong, separates even less (AUC 0.65, B not significant).** The owner heard the untuned probe as awful; a critic that scores real speech at 23% top-1 cannot yet express that. Treat today's critic as a working pipeline, not as a meter.

## Limits (all of them)

- 2 real speakers, 1 to 3 clips per sound each. Cross-speaker, cross-recording-setup, cross-codec (both mp3). The sound identity is learned from one example per class plus augmentation. This is why accuracy is 23-41%.
- Only 22 sounds enter the comparison (those that the teacher recorded, minus Jugnu's gaps); digraphs, vowel teams and r-vowels are untested; `aw-au` cannot be scored.
- Per sound the probe has 1 clip and the real set 1 to 3, so per-sound lines are single observations.
- Config selection used the same two speakers as the sanity run; the grid differences are inside the noise.
- Embedding cosine distance is dominated by speaker and recording differences when only one or two speakers exist.
- A sound-ID classifier trained on isolated clips may accept a sound with a schwa tail or wrong length; it judges identity, not the teacher's length and purity rules. Pair it with the signal gates.
- Letter-name flag as above. Whisper cannot hear hisses and hallucinates on short clips (research 03).
- Nothing here was checked by ear.

## Retraining when `harvest/manifest.jsonl` exists

1. Needed per row: `path` (absolute, or relative to the manifest file), `sid`, and a real speaker id in `spk` (the speaker-held-out splits and the augmentation switch depend on it; with one speaker the script warns and cannot validate). `status` rows `known_wrong`, `unreviewed`, `rejected` are skipped by default; if harvest uses one of those words for usable clips, pass `--status <the values to keep>`.
2. `python train_critic.py --manifests ../refdata/manifest.jsonl ../harvest/manifest.jsonl --out model_v2` re-runs the selection with LOSO over all speakers (embeddings are cached in `critic/cache/`, so a re-run only embeds new clips).
3. For a fair gauntlet, hold speakers out of the model: add `--exclude-spk <speaker ids>` when training and put exactly those speakers' clips (a manifest of their rows) in `compare.py --real`. Never score the clips the model trained on.
4. Then `compare.py` and `separation.py` against the generated set, and re-check that the critic still scores known-wrong clips worse than held-out real before trusting a number. Recalibrate the letter-name flag on the new real clips first.

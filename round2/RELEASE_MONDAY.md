# RELEASE MONDAY: what is frozen, what is deployed, what must be true

Written 2026-12-19 (Kamal: "keep the training going, we want the model ready by Monday"). Training runs until the freeze and keeps going after it; only what exists at the freeze can be released.

## 1. Freeze: Monday 2026-12-21 08:00 PKT

At 08:00 PKT take one snapshot of the two best models **by the gates below**, nothing newer.

```bash
ssh spark 'cd ~/kamal/phonics-model/round2 && mkdir -p FROZEN_2026-12-21 &&
  cp speaker_r10/res/BEST_SPEAKER.txt FROZEN_2026-12-21/ && readlink speaker_r10/res/bake/BEST > FROZEN_2026-12-21/BAKE_BEST.txt &&
  cp listener_v9/BEST_LISTENER.txt FROZEN_2026-12-21/ && cp listener_v9/t2/ANALYSIS.json FROZEN_2026-12-21/ &&
  cp speaker_r10/logs/vowtest.txt speaker_r10/logs/ruler.txt speaker_r10/logs/gen_variants.tsv listener_v9/stages10.json FROZEN_2026-12-21/ &&
  cat TRAIN_STATUS.txt > FROZEN_2026-12-21/TRAIN_STATUS.txt'
```

- **Speaker candidate** = `res/BEST_SPEAKER.txt` (x3 gate: fewest m/n/sh/l/y heard, then fewest vowels heard, ruler floor 0.543) **and** its bake is finished (`res/bake/<tag>fix_p228/best_clean.json`, `BAKE_DONE`). A new best that appears after about 06:30 PKT has no finished bake: it is not eligible, the previous best with a bake is used.
- **Listener candidate** = best of `BEST_LISTENER.txt` (pick9: T1c) and every `td*`, `se*`, `pd*` student, judged **on T2** (`t2/ANALYSIS.json`, thresholds fitted on the calibration side only, speaker-bootstrap CI). The fixed teachers `tf*` are not shipped by themselves; they only matter through their `td*` students.
- Nothing is deployed from the freeze automatically. Whoever releases (Kamal or Kamil on Kamal's "go") runs section 2 only for the parts that pass section 3.
- To stop new work at the freeze: `touch ~/kamal/phonics-model/STOP_NEW` (running jobs finish). Training for after Monday continues if the file is absent.

## 2. What is deployed, and where

Today's live pair is **speaker Yg9_250 + listener td5b 3 MB** (speaker deployed 2026-12-19, listener 2026-12-20; X1 is the rollback). A part that fails its gate stays as it is.

| # | Where | What changes | How |
|---|---|---|---|
| 1 | **Spark live app** (`phonics-lab`, https :8747, basic auth, `~/kamal/phonics-model/live`) | speaker: fixnoise ONNX + `best_clean` takes of the frozen speaker (voice p228); listener: frozen student ONNX + `thresholds.json` (built from `round2/listener_v7/preds/calib_<run>_3mb.json`, shipped S25 per-sound calibration at x=0.10); Compare tab label and model notes | `phonics-lab`: `SPEAKER_ONNX=… SPEAKER_CFG=… TAKES_DIR=… VOICE=vctk_p228 LISTENER_DIR=… ./scripts/fetch-models.sh`, `RESCORE=1 ./scripts/fetch-compare.sh`, `./scripts/deploy-spark.sh`; then `test/e2e.py` (47/47 generations match stored takes, max diff ~5e-5) and `test/e2e_compare.py` ALL OK, and a live check (first 8 sounds, 191 compare clips answer 200, no console errors). Record md5 of the speaker and listener ONNX in the RUNLOG. |
| 2 | **Orenda public build** (`Orenda-Project/phonics-lab`, `dist-public`, GitHub Pages) + the models page row on `tinkering-rnd` (phonics-models) | same two models as row 1, same takes; scores on the models page row | `node scripts/build-public.mjs` after the fetch above, commit with explicit paths, `git pull --rebase --autostash`, push. Add/replace the model row with the frozen tag, T2 numbers and the date. |
| 3 | **Hugging Face `oyekamal/phonics-models`** (public, visibility unchanged) `latest/` | `latest/speaker/` (`speaker.onnx`, `sounds.json`, `takes.json`, `say.py`, model card) **and the train weights** (`ckpt` of the frozen step, the exact file the ONNX was exported from, plus `Yg…`-style config line: csv, lr, seed, base from `gen_variants.tsv`); `latest/listener/` (`listener_<tag>_tiny_3mb.onnx`, `thresholds.json`, `check.py`, `scorer.py`, `listener_v4_features.py`) **and the student train weights** (`3mb.pt`, `train.log`); if the winner is a `td*` student also its fixed teacher (`runs/tf*/final.pt`, `verifier.pt`, ~1.3 GB) | spark never holds an HF token: copy from spark to the laptop `hf_upload/latest/…`, upload from the laptop (the `scripts/hf_sync.py` route; check repo is public before and after, sizes against local). Update the model card scores. |
| 4 | **GitHub README** (`Orenda-Project/phonics-model` `README.md`, and the listener/speaker lines in `phonics-lab/README.md`) | current model names, x3 and T2 numbers, "what changed since 12-19", honest limits (ng, th-quiet, zh, w never clean; added-vowel wrong accept) | edit, `git add` explicit paths, `git pull --rebase --autostash`, push. Same numbers as the HF card and the models page. |

Order: 1 (spark, easy to undo) -> verify -> 2 (public) -> 3 (HF) -> 4 (README last, so it never points at something not yet up). Roll back = re-run the same steps with the previous tag (Yg9_250 / X1; both stay on spark and in HF `internal/2026-12-18/` and `internal/2026-12-19/`).

## 3. What must be true for each part to replace the current one

Counts are the 3-draw x3 vowel test (153 takes over three voices) and T2 (6,585 rows, 51 speakers, 47 sounds; thresholds fitted on the calibration side only).

**Speaker** (replaces Yg9_250 = 75 vowel heard + 18 m/n/sh/l/y = 93):
1. x3 gate: **(vowel heard / 153) + (m/n/sh/l/y heard / 45) <= 89**.
2. ruler (mean v6) at least 0.543 (0.03 under X2_8000), checked, not provisional.
3. bake finished for it (`best_clean.json`, 47 takes, `res/bake/BEST` points at it) and the 47-take table shows no sound that was clean with Yg9_250 and is not now.
4. ear check not required for the gate, but nothing is called "listened to" in the card until someone has.

**Listener** (replaces X1 3 MB, T2 oracle accept 68.0 at 10% wrong accept):
1. **T2 oracle accept at 10% wrong accept >= 71**, **or** the **added-vowel wrong-accept (T2 type AV) is at most half of X1's (17.1 overall, AV 28-35%)**, with the other wrong-accept types not worse than X1's by more than 2 points.
2. Safety (revised 2026-12-19 by Kamal's release instruction; replaces the stricter "T1c >= 55 / <= 10" line): **T1c calibrated accept >= 52 and wrong accept <= 12**. Why: T1c has only 76 correct clips, so +-5 points is noise (one clip = 1.3 points); the old line rejected td5a on a coin-flip margin. Children accept not more than 3 points under X1 stays as a reported number.
2b. **Natural added-vowel (gate added 2026-12-19):** accept of real Chaski "muh"-type clips (`logs/natural_av_check.md`, NAT_VOWEL, S25) at most half of X1's.
2c. **Phone clean check, gate 3 (replaced 2026-12-20 by the recogniser-confirmed set `round2/listener_v9/g3/`; the 84/42-clip check above could not be decided).** The set: correct clips that the phone recogniser (phonrec10, `scripts/build_g3set.py`, labels in `g3/G3_LABELS.tsv`, md5s in `g3/G3_MD5SUMS.txt`) confirms (consonant: target heard and no vowel after it; vowel: target-family phone heard), phone-ised with the fixed gate-3 chain (300-3400 Hz, mu-law, 15 dB noise, pad to 2 s, 3 per-clip-seed draws). **Decision set = T2H (held-out Hillenbrand test speakers + the 2 held-out T1c web speakers, not Chaski-derived) + NNP (the 10 held-out NNCES child speakers, phone-ised, `scripts/build_g3nn.py`, `build_g3nnph.py`)**: 442 CLEAN clips, 41 speakers, 124 consonant clips from 12 speakers. VAL (cal_vc, 4 speakers whose negatives fit the thresholds) is NOT in the decision, only reported. Score with each model's OWN packaged thresholds (`calib_<run>_3mb.json` shipped_thresholds, `scripts/score_g3c.py`; sensitivity: gate3_ph Pool.fit x=0.10), report accept with a speaker-cluster bootstrap and the paired difference to X1 (`scripts/analyze_g3c.py`). **Rule: the candidate's CLEAN accept is no more than 5 points under X1's, and the lower 95% CI bound of the difference is above -10, on the pooled decision set AND on its consonant subset.** Also report accept on the vowel-heard clips (rejecting is wanted) and wrong accept on neighbouring sounds on children (the candidates' is about twice X1's: say so in the card). Known limits: the phone chain is simulated; real phone recordings of clean isolated consonants do not exist in the data; 40 of 47 sounds are covered.
3. Size 3 MB or smaller (the web app budget); the ONNX runs in `listener_v4_features` + the app's TTA path unchanged (parity test `test/make_fixtures.py` + `test/e2e.py`).
4. thresholds built from the calibration files of that run only.

If both gates fail, nothing is deployed Monday; the RUNLOG gets one line with the best numbers and the gap.

## 4. What the weekend is trying (so the Monday table is readable)

Speaker families in the generator (each 1 in 3 generated runs, 1000 steps max, scored by the same x3 gate): `Ys*` strict-clean data from the best, `Yw*` weak-sound focus (l y ng r w qu zh th-quiet, lower lr) from the best, `Yf*` fresh base (Piper alba or X2_8000) with the strict mix. Config of every run: `speaker_r10/logs/gen_variants.tsv`.
Listener families: `tf*` fine-tune the big teacher with added-vowel / "muh" / letter-name negatives and a new verifier (one stage at a time), `td*` 3 MB students distilled from a fixed teacher, `se*` students with stronger hard negatives (MUHMIX / AVMIX 0.15-0.25, no distillation on those clips). All scored on T1c (queue `evaluate`) and T2 (`t2_watch.py`, prefixes pd td se tf).

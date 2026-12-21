# td5b / tf5 training-data lineage and licence check (2026-12-21)

Question (paper agent, blocks the arXiv submission): did the live public listener td5b (HF `oyekamal/phonics-listener`) train on children's speech or on unclear-licence audio, and did it see the early-literacy screening set?

Method: read-only on spark (`~/kamal/phonics-model/round2/listener_v9`, `listener_v7`, `listener_v6`, `listener_v4`): `logs/train_td5b.log`, `logs/train_tf5.log`, `stages10.json`, `scripts/ds9.py`, `ds11.py`, `train_teacher11.py`, `train_tiny11.py`, `verify11.py`, the `*.idx.jsonl` pack indexes, `registry6.jsonl`, `v9_pos.jsonl`, `pairs7.pkl`, `cal_rows.pkl`, `thresholds.json`. Row counts below were computed from those index files (metadata only; no audio opened, played or copied). Licences are taken from the project's own tables (README, RUNLOG, `research/05-licences.md`, `round2/*/RESULTS.md`); I did not re-verify them on the dataset pages, so "unclear" means the project itself never settled it.

## 1. The chain

```
td5b  (3 MB student, 3000 steps, seed 451, lr 3e-4, bs 96, init = se1, teacher = tf5 + tf5 verifier)
  args (train_td5b.log):  --data hil,r2,r3,chk,pcoll,ln7  --packs work/nnces,work/l2arctic,work/elit  --list all
  env shares: PLMIX .10  CHILDMIX .06  MUHMIX .10  AVMIX .05  AVCMIX .15
  init se1 <- X1 <- I <- G <- F  (listener_v7 overnight chain; F and X1 are documented as trained on L2-ARCTIC, Hindi letter names, early-literacy, GPL phoneme set)
tf5   (xlsr teacher, 800 steps, init = c5_chk, KL anchor to c5_chk)
  args (train_tf5.log):   --data hil,r2,r3,chk,pcoll,ln7  --packs work/nnces,work/l2arctic,work/elit  --list all
  verifier (verify11, 3 seeds): --data hil,r2,r3,chk, plus so762 + Common Phone stage-1 packs (train), plus VCTK muh/added-vowel bad rows, plus AVc rows
c5_chk (= "v6 teacher"): init stage1 (s1_xlsr: so762 + Common Phone + `round2/voices` conversions, 1000 steps), then 800 steps on hil,r2,r3,chk
```

Key finding: **`--list all`**. The "clean licence" filter in `ds9.py` (`--list clean`) was NOT on for tf5, td5b or se1. It would also not have been enough: it filters only the registry arms and two packs, and leaves `ln7` negatives, `ds11.AVc`, and the verifier data untouched (section 4).

Not the winner file: `listener_v9/BEST_LISTENER.txt` (written 10:39 today by `pick9.py`) names the se1 3 MB student as the best of the 3 MB candidates by its machine scores. The public/live listener is still td5b (RUNLOG 2026-12-20 GAUNTLET A and 2026-12-21 MONDAY FREEZE; ONNX md5 04752c60). se1 is td5b's init, so the lineage below covers both.

## 2. Table: every source td5b/tf5 saw

"Rows" = what td5b/tf5 trained on (train split only) unless stated. Teacher = tf5 fine-tune + tf5 verifier (+ c5_chk init). Student = td5b. Thr = used to fit the shipped `thresholds.json`.
Share = approximate share of td5b's training draws (computed from the mix: web .187, hillenbrand .119, static neg .068, dyn .119, replay packs .357, v9-new .15, each times 0.54, plus the five v11 parts 0.46).

| Source (dataset id) | Rows (train) | Teacher | Student | Thr / cal | Licence (project record) | Child or adult | Status |
|---|---|---|---|---|---|---|---|
| **early-literacy-screening** (Kaggle re-upload of a competition set; pack `work/elit`, src `early_literacy`) | 45,022 phone cuts from 5,488 recordings (3,667 distinct file ids in train; no speaker ids, split by filename hash). val 8,040 / test 8,007 NOT used for anything | yes (tf5, `--packs ... elit`) | yes (td5b, same packs) | no | doubtful (re-upload, owner unknown); RUNLOG 2026-12-14: "internal only" | **child** (grades 2+; reading tasks) | **CHILD + UNCLEAR** |
| **NNCES children** (Kaggle, 50 Telugu-L1 children aged 8-12; pack `work/nnces`) | 31,831 cuts, 35 children | yes | yes | yes: `nnval` 2,906 phone-ised rows (5 children) are in the threshold pool; `nn` test 6,478 rows (10 children) eval only | CC0-1.0 per dataset metadata | **child** | CHILD (licence OK) |
| **speechocean762** (pack `so762`, stage-1 replay; also verifier stage-1 rows) | child 28,784 (94 children, aged 6-15); adult 32,490 (93) | yes (replay pack + verifier) | yes (replay pack) | no | CONFLICT: OpenSLR says CC BY 4.0, HF card says Apache-2.0; project filed it "internal research" | child + adult | CHILD (child part) + UNCLEAR |
| **Hillenbrand 1995 vowels** (`hil`, src hillenbrand) | child 372 clips (31 children), adult 768 (64). val: child 60 / adult 120 | yes | yes | yes: val rows (1,260 incl. clean+phone copies, incl. child) are in the threshold pool | not found / UNVERIFIED ("posted with the author's permission") | child (part) + adult | CHILD (small) + UNCLEAR |
| **Common Phone** (pack `cp`, from Common Voice) | 168,429 adult cuts, 5,021 speakers | yes | yes | no | CC0 + Common Voice terms (no speaker re-identification) | adult | OK |
| **L2-ARCTIC** (pack `work/l2arctic`) | 17,506 cuts, 15 adult non-native speakers | yes | yes | no | CC BY-NC (Kaggle field "unknown") | adult | **NC** |
| **Hindi-speaker letter names** (`ln7`, neg7_extra) | 78 negatives (3 speakers) | yes | yes | no | CC BY-NC-SA | adult | **NC** |
| **Kaggle phoneme sound collection** (`pcoll`, registry7_extra) | 40 clips x4 repeats, one voice | yes | yes | no | GPL-3.0, origin unknown | adult | UNCLEAR |
| **Chaski phoneme project** (arm `chk`) | 583 train clips (+110 flagged); test 147 | yes (+ verifier + AVc consonants x4 weight) | yes | yes (11 held-out speakers enter the M3 pool, leave-one-speaker-out for eval) | page not readable by the project's fetcher; vc_aug README calls it `cc_by_chaski`; research/05 says UNVERIFIED | adult (crowd phone) | UNCLEAR |
| **Web small-voice arms r2** (GitHub repos: yougotwill/phonics-esl 209, Tabishsohail/buzzphonics 55, Masoud-EAL/LearntoRead 43, joy48poop/letter-sounds 14, OddbeakerLLC/phonics-speed-challenge 25; Oxford Owl phonemes 46) | 392 | yes | yes | no | mixed repo/web audio, licences not audited (per speaker_r9 RESULTS) | adult | UNCLEAR (excluded by `--list clean`) |
| **Web small-voice arms r3** (9 GitHub phonics apps) | 417 | yes | yes | no | not audited | adult | UNCLEAR (excluded by `clean`) |
| **ReadingCraft** (src readingcraft) | 47 | yes | yes | no | all rights reserved | adult | **RIGHTS RESERVED** |
| **human_teacher** clips | 41 | yes | yes | no | private recordings, not cleared for release | adult | RIGHTS RESERVED |
| **web_polyu** + aug_safe from it | 44 + 909 augmented (v9_pos) | yes | yes | no | web audio, not audited | adult | UNCLEAR (excluded by `clean`) |
| v9_pos other: `harvest_r2:research` 180 (YouTube standard licence), `harvest_r2:cc` 36 (CC BY), `vc_aug` 106 (voice conversions of teacher/public clips, licence flags `gpl_kaggle`, `elevenlabs_tts_origin`, `teacher_derived`) | 322 | yes | yes | no | research tier = standard YouTube licence; cc = CC BY; vc_aug mixed | adult | UNCLEAR / rights reserved (tier `all` only) |
| v9_pos `aug_safe:chaski:real` 225 and `vctk_cut` 4,406 | 4,631 | yes | yes | no | CC BY 4.0 (VCTK), Chaski as above | adult | VCTK OK; Chaski UNCLEAR |
| **VCTK unused cuts** (PL 26,345 / MUH 18,440 / AV 18,440 / CHILD 26,345) | 26,345 cuts (60 train speakers) | yes | yes | no | CC BY 4.0 (attribution) | adult. The "CHILD" part is the same adult cuts pitch/formant-shifted by 1.15-1.45, **not child recordings** | OK |
| VCTK-derived `vc_aug` / `round2/voices` conversions used in stage 1 of c5_chk | not counted here | via init | via init | no | converted from teacher and public reference clips; flags carried | adult | UNCLEAR (not re-audited) |
| Hand-made negatives `neg6` | 99 | yes | yes | no | project-made | adult | OK |
| Threshold pool extras (not training): `val` web sets web_gh_letter_sounds 148, web_newcastle 119, web_wikimedia 332 (x2 for phone copy); CAL rows from VAL-speaker conversions 12,860 | pool only | no | no | yes | web audio, not audited | adult | UNCLEAR (calibration only) |

Child speech in td5b's training, counted:

| Child source | Train rows | Approx share of draws |
|---|---|---|
| early-literacy-screening | 45,022 | 4.8% |
| NNCES | 31,831 | 4.3% |
| speechocean762 children | 28,784 | 2.2% |
| Hillenbrand children | 372 | about 2.1% (small set, heavily re-drawn) |
| **Total real-child train rows** | **106,009** | **about 13% of all draws** (59% of the replay-pack part) |

Where child speech sat, by split: train (all four above); validation: elit val 8,040 (unused), NNCES val 3,257 cuts (2,906 pool rows, 5 children), so762 child val 3,506, Hillenbrand child val 60 clips; **threshold fit**: NNCES val (5 children) and Hillenbrand val (incl. 60 child clips); cal rows: none; test (eval only): NNCES test 8,424 cuts (10 children), so762 child test 4,854, Hillenbrand child test 120. The early-literacy set was **train-only** for td5b/tf5: it is in no cal, threshold or test set (grep of `build_t2`, `score_t2`, `build_pairs7`: no hit).

The log settles the open question: **td5b saw the early-literacy set**, directly (its `--packs` list names `work/elit`, `--list all` keeps it) and indirectly through tf5 (same packs) and through init se1 <- X1 <- I <- G <- F.

## 3. Verdict

1. **Yes.** The public td5b weights depend on unclear-licence data (early-literacy-screening re-upload; speechocean762 licence conflict; Hillenbrand, Chaski, web arms, GPL set unverified), on non-commercial data (L2-ARCTIC, Hindi letter names) and on rights-reserved clips (ReadingCraft, teacher clips), and on children's speech (about 106k cut rows from four datasets, about 13% of draws; the early-literacy set alone is 45k).
2. The HF card already says CC BY-NC 4.0, "research preview, not for commercial use", and names "L2-ARCTIC, letter-name and early-literacy data". It does NOT name the child datasets (NNCES, speechocean762 children, Hillenbrand children), the GPL set, ReadingCraft/teacher clips, or the YouTube research tier. The repo README table for the earlier model lists them; the HF card is thinner than the README.
3. The house rule says "no child recordings and no unknown-licence clips in public builds". The public repo holds no audio, only weights, but the weights are a derivative of both. Whether weights count as a "build" under the rule is Kamal's call; the paper must not claim a clean-data model.

## 4. Smallest fix (options, nothing changed in any public repo)

**Option 0, no compute (recommended for the paper deadline).** Keep td5b on HF as is (already NC). Edit the HF card and the paper's data section to list exactly the table above: NC, unclear and child sources, and say "weights trained partly on children's speech from public corpora (NNCES CC0, speechocean762, Hillenbrand, a Kaggle early-literacy re-upload of doubtful licence); research preview; not a clean-data model". The paper then reports td5b as a research-tier result. Cost: about 1 hour of writing. Residual risk: the early-literacy owner could object; mitigate by retraining (Option 1) before any non-NC release.

**Option 1, retrain without unclear/NC/rights-reserved rows, children from CC0/CC BY only (about 5-6 h wall on the loaded spark).** Drop early-literacy, L2-ARCTIC, `ln7`, `pcoll`, ReadingCraft, human_teacher, web_polyu, r2, r3, `v9_pos` tier `all`, vc_aug. Keep Common Phone, VCTK cuts, NNCES (CC0), Chaski (once its licence is read), speechocean762 and Hillenbrand (only if their licences are confirmed, else drop). Code changes needed, because `--list clean` alone is not enough:
- `ds9.py`: `clean` must also drop `ln7` negatives and `pcoll`, and `elit`/`l2arctic` packs (it only does so if they are passed in `--packs`; pass `--packs work/nnces`).
- `ds11.AVc`: its registry filter includes arms `r2`, `r3` without the clean check (add `r["arm"] in ("chk","base")` and the RESTRICTED_SRC filter).
- `train_teacher11.py` / `verify11.py`: `--verify-data` must be `hil,chk` (not `hil,r2,r3,chk`) and the verifier's so762 pack must drop children if option 2 is wanted.
- init chain: neither c5_chk (trained on r2/r3) nor se1/X1 (saw everything) is clean. Start the teacher from a fresh stage 1 (the `s1_xlsr` stage1.pt no longer exists on spark: re-run, 1000 steps, about 12 min) and the student from scratch (no `--init`).
Time on spark (timings from the logs, box at 94% GPU use by other jobs): stage 1 about 12 min; c5-clean 800 steps about 30 min; tf-clean 800 steps about 24 min + verifier about 22 min; student from scratch: td5b took 76 min for 3000 steps from a trained init, so allow 6000-8000 steps = 2.5-3.5 h; score, thresholds, export, T2 eval about 30 min; edits and smoke tests about 1 h. **Total about 5-6 h wall, one light job at a time** (house rule: spark light load). Expected cost: less clean accept (td5b's gain came from a teacher that learned from phone-channel Chaski data; fresh chain may land nearer X1's 68 on T2). Re-run gate 1-4 of `RELEASE_MONDAY.md` before replacing anything.

**Option 2, also no child recordings at all.** As Option 1 plus drop NNCES, so762 children, Hillenbrand children, and rebuild the threshold pool without `nnval`. Same 5-6 h, but the model loses its only child-voice training and eval; the "children" columns in the paper tables could no longer be reported. Only choose this if Kamal reads the house rule as covering weights.

**Option 3, restrict the HF repo.** Make `oyekamal/phonics-listener` private (or gated) until Option 1 finishes, keeping the NC card. Zero compute. Note the public card links and the Orenda phonics-lab page load td5b from HF, so the public demo would break (the speaker and `phonics-models/latest` also hold td5b). Not recommended unless the early-literacy owner objects.

## 5. Caveats

- Licences are the project's own records; none re-fetched from dataset pages today. Chaski, Hillenbrand, speechocean762 and the web arms are "unclear" because the project never closed them, not because they were found bad.
- Child share is estimated from the mix weights in `ds9.py`/`ds11.py`, not measured from a run; row counts are exact (index files).
- The `train/td5b_3mb.pt` PyTorch weights and `train/tiny*.py` are also public in the HF repo; same dependency applies.
- `round2/voices` (stage-1 extra for c5_chk) and `vc_aug` conversions were not itemised per row; their licence flags are listed in `round2/vc_aug/README.md`.

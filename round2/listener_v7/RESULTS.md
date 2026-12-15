# Listener v7 results (updated 2026-12-14 evening; v8 night queue still running)

Every number is a machine score on held-out speakers (except where marked). Nobody has listened to any of it. Thresholds come from validation speakers only; splits are speaker-disjoint (asserted in code) except the early-literacy set (no speaker ids).

## Short answer

- **Shipped export = run F (v7F), 1/3/5 MB ONNX in `export/`** (run B files kept in `export/B_runB/` on spark). Runs B, D, E, F, G are all within noise of each other on the 76-clip T1c test (3 MB calibrated accepted 43-49% at 6-8% wrong). F 5 MB is the best single tiny: T1c 53% accepted at 6% wrong, children 40/8, Chaski 39/14.
- **Does the new tiny beat v5 tiny 3 MB? No on clean T1c accept (v5 58% but at 17% wrong; v7 about 47% at 7-8% wrong; v6-protocol accept@10: 36 vs 58). Yes on held-out Chaski phone speakers (v7 40/15 vs v5 7/6) and on wrong-clip rejection (about 73% vs 45% called wrong on T1c).** Top-1 on T1c is level at 50-53.
- Big model (c5 + calibration) is still far ahead: T1c 74/7. The student is the gap (about 47 vs 74); more steps (D), more data (E, F) and narrowband augmentation (G) moved it by 1-4 points only.
- Target (80% correct accepted at <=10% wrong, letter names rejected >=85%): **not met by any model.** Letter names: 95-96% rejected (v6 protocol); on the held-out Hindi-speaker letter names (52 clips, val+test speakers) F 3 MB accepts 1, calls 44 wrong, 7 not sure.
- Ear agreement (owner's clips): v7F 3 MB accepts 52% of his "correct", 37% of "close", 11% of "wrong" (v5: 78 / 67 / 26).
- Three-way output (correct / not sure / wrong) rates are in the tables below (target 10% and 5%).

## Run history (same recipe, distilled from big c5; 3 MB; calibrated M3 accepted / wrong accepted)
| run | what changed | steps | T1c | Chaski LOSO | NNCES child |
|---|---|---|---|---|---|
| B | v6 mixture + NNCES child cuts | 8000 | 45 / 8 | 38 / 15 | 36 / 7 |
| D | B + 6000 more steps (lr 1e-3 restart) | +6000 | 43 / 7 | 42 / 16 | 38 / 7 |
| E | B + phoneme collection (x4), Hindi letter names, L2-ARCTIC | +6000 | 47 / 8 | 46 / 16 | 40 / 8 |
| F | E + early-literacy cuts | +6000 | 49 / 7 | 40 / 15 | 40 / 8 |
| G (v8) | F + 35% strong 1-3 kHz low-pass on student input, real clips x8 | +6000 | 45 / 7 | 48 / 17 | 40 / 8 |

More steps alone (D) did not help; loss was flat near 1.58 (3 MB) from step 7000.

## Every dataset used in training (clip counts)
- Hillenbrand vowels, web small-voice arms r2/r3, Chaski train arm: the v6 mixture, train speakers only. Run E log: 1,684 web-type isolated clips (incl. 160 from the phoneme-collection repeats) + 1,140 Hillenbrand clips, 155 speakers (per-arm counts in `logs/trainE.log` on spark).
- Stage-1 replay packs (so762, Common Phone): see the v4 run log for counts.
- NNCES children (CC0 per metadata): 43,512 phone cuts; train 31,831 (35 children), val 3,257 (5), test 8,424 (10).
- L2-ARCTIC adult non-native (24 speakers; Kaggle licence field "unknown", original CC BY-NC; INTERNAL ONLY): 24,216 cuts; train 17,506 (15 speakers), val 4,953 (5), test 1,757 (4), 46 sounds. Dev/test label files have no correctness flags: a phone counted as correct only when the transcript had the same length and phone.
- Phoneme sound collection (Kaggle, owner-approved, one voice): 40 usable clips of 43 files (skipped A, A-AH, OW.mp3), train only, repeated x4 (x8 from G on). Two labels are suspect (EH = EY and Z = ZH are the same audio).
- Hindi-speaker letter names (Kaggle, CC BY-NC-SA; INTERNAL ONLY): 130 clips (26 x 5 speakers; assumes files 001-026 are A-Z, not checked by ear): 78 train (3 speakers) as hard negatives, 26 val, 26 test.
- Early-literacy-screening (Kaggle competition re-upload, licence doubtful; INTERNAL ONLY): 11,626 correct clips considered, 5,488 aligned; 61,069 phone cuts: train 45,022, val 8,040, test 8,007. No speaker ids, split by filename hash: the same child can be in train and val/test, so child-held-out claims cannot be made from it. Used in runs F and later only.
- Not used: US pronunciation words (licence tag does not cover scraped audio), NNCES spontaneous speech.

NNCES details:
- NNCES (Kaggle copy, CC0-1.0 in the dataset metadata, 50 Telugu-L1 children aged 8-12, 10,000 wav at 44.1 kHz stereo): the download has **no transcripts** (the description says there are word-level ones; they are not in the copy). Spontaneous speech (5,000 clips) is not used: no transcript and accented child speech.
- Read speech (5,000 clips): every child reads the same 9 sentences plus a counting task, 10 times. The prompt of each clip is recovered by matching a free phone decode (HuBERT phoneme-en CTC, the aligner family used for the so762 cut) against the 9 prompts (normalised phone edit distance <= 0.6 and a 0.08 margin to the second-best prompt). 3,098 of 5,000 clips matched. (ASR was tried first and dropped: too slow on the shared GPU.)
- The canonical phones of the matched prompt are force-aligned to the clip (CTC Viterbi). A phone is kept only if the recogniser's own greedy decode agrees (edit flag 0) and its probability margin is at least -0.7. 43,512 cuts kept (cap 30 per child per sound), core + 0.10 s context, same pack format as the stage-1 data (`work/nnces.*` on spark, not in git).
- Split by child, asserted in code: 35 train / 5 val / 10 test children. Sound coverage 42 of 47 (not covered: schwa-r variants and a few rare ones; see `data/nnces.stats.json`).
- Caveats: labels come from the prompt text plus the recogniser, nobody checked them by ear; accented speech means the recogniser's "heard" phone can differ from what a native listener hears; cuts come from words, not isolated sounds.

## Why the owner-approved phoneme clips are mostly rejected (big model c5)
Before training on them: big accepted 10/40 (top-1 22/40), tiny B 2-6/40. My first harness fed un-prepped audio to the big model (a harness bug; `scorer.py` expects the prepped clip). With the correct path: 13/40 accepted, 23/40 top-1.
- Level: no effect (x0.3 gives the same 13).
- Length: clips are long (median trimmed 1.43 s vs 0.47 s T1c, 0.58 s ear clips), some with repeats. Cropping to 0.6 s around the loudest point: 13 -> 20 accepted, T1c 68 -> 71, but ear-review wrong accepted 0 -> 11%, so it is not applied.
- Bandwidth: 99% of the energy is below about 3 kHz in most clips (some below 1.3 kHz). Low-passing real T1c to 3 kHz: 68 -> 63 accepted, top-1 67 -> 59; ear correct 56 -> 33; at 2 kHz: 41. So narrow bandwidth costs real accepts.
- Sounds and labels: stops 0/8 accepted; EH/EY and Z/ZH duplicates.
- Not measured: bandwidth of the speaker-model outputs (their clips are 0.58 s, so length is not their problem). After training on the clips (E/F) the models still accept only 7-10 of 40 at target 0.1 (a training fit, not held-out).
- Per-clip table: `logs/diag7.txt` on spark.

## Calibration method
Method: validation speakers only (web small voices + Hillenbrand val, clean copy and phone-degraded copy; NNCES val children; Chaski through leave-one-speaker-out), wrong clips = neighbour sound, random sound, consonant plus added vowel, artefact, letter name, all asked for the sound they claim. Four methods:
M0 v6 style (one threshold, clean validation), M1 one threshold from clean + phone-degraded + child validation, M2 per condition (clean | phone) with a clip-level detector, M3 per condition plus per sound (shrunk to the condition threshold). The nominal wrong-accept level is chosen by grouped cross-validation over validation speakers so that held-out validation speakers land at 10%.
The clip-level condition detector is weak (63% on val clean-vs-degraded), so M2 and M3 are mostly M1 with per-sound adjustments.



## Tables (generated by `scripts/report7.py`)

### calibrated (M3 = per-sound + per-condition, nominal x chosen by cross-validation on validation speakers): accept of correct / wrong accepted (macro of 5 wrong types)

| model | T1c clean | T1c phone-sim | Chaski held-out (LOSO) | NNCES child test | top-1 T1c / Chaski / child |
|---|---|---|---|---|---|
| v5-tiny-3MB | 58 / 17 | 47 / 14 | 7 / 6 | 35 / 11 | 51 / 10 / 29 |
| v7B-3MB | 45 / 8 | 37 / 8 | 38 / 15 | 36 / 7 | 51 / 88 / 35 |
| v7D-3MB | 43 / 7 | 38 / 6 | 42 / 16 | 38 / 7 | 50 / 88 / 38 |
| v7E-3MB | 47 / 8 | 37 / 7 | 46 / 16 | 40 / 8 | 53 / 90 / 38 |
| v7F-3MB | 49 / 7 | 36 / 8 | 40 / 15 | 40 / 8 | 51 / 90 / 36 |
| v7F-5MB | 53 / 6 | 42 / 6 | 39 / 14 | 40 / 8 | 50 / 88 / 38 |
| v8G-3MB | 45 / 7 | 36 / 8 | 48 / 17 | 40 / 8 | 49 / 89 / 37 |
| v8G-5MB | 50 / 7 | 41 / 7 | 44 / 15 | 41 / 8 | 54 / 88 / 38 |
| v6-big-c5 | 74 / 7 | 58 / 9 | 56 / 14 | 43 / 9 | 67 / 95 / 38 |
| big+ver7 | 67 / 6 | 51 / 6 | 33 / 9 | 71 / 11 | 66 / 95 / 38 |

### ablation of the calibration method (accept correct / wrong accepted)

| model | method | T1c clean | T1c phone-sim | Chaski LOSO | NNCES child |
|---|---|---|---|---|---|
| v5-tiny-3MB | M0 (x*=0.1) | 59 / 16 | 50 / 15 | 9 / 7 | 35 / 12 |
| v5-tiny-3MB | M1 (x*=0.08) | 55 / 15 | 49 / 14 | 7 / 6 | 31 / 10 |
| v5-tiny-3MB | M2 (x*=0.1) | 59 / 16 | 50 / 14 | 10 / 8 | 36 / 12 |
| v5-tiny-3MB | M3 (x*=0.08) | 58 / 17 | 47 / 14 | 7 / 6 | 35 / 11 |
| v7B-3MB | M0 (x*=0.1) | 33 / 5 | 29 / 6 | 43 / 16 | 25 / 4 |
| v7B-3MB | M1 (x*=0.12) | 45 / 8 | 33 / 8 | 59 / 22 | 39 / 9 |
| v7B-3MB | M2 (x*=0.1) | 38 / 7 | 30 / 6 | 47 / 18 | 30 / 6 |
| v7B-3MB | M3 (x*=0.08) | 45 / 8 | 37 / 8 | 38 / 15 | 36 / 7 |
| v7D-3MB | M0 (x*=0.1) | 34 / 5 | 29 / 5 | 40 / 16 | 24 / 4 |
| v7D-3MB | M1 (x*=0.1) | 38 / 7 | 34 / 7 | 54 / 19 | 34 / 7 |
| v7D-3MB | M2 (x*=0.1) | 39 / 7 | 33 / 7 | 56 / 21 | 36 / 7 |
| v7D-3MB | M3 (x*=0.08) | 43 / 7 | 38 / 6 | 42 / 16 | 38 / 7 |
| v7E-3MB | M0 (x*=0.1) | 36 / 5 | 29 / 6 | 39 / 13 | 26 / 4 |
| v7E-3MB | M1 (x*=0.1) | 42 / 7 | 33 / 7 | 50 / 18 | 35 / 7 |
| v7E-3MB | M2 (x*=0.1) | 46 / 7 | 34 / 7 | 56 / 20 | 40 / 8 |
| v7E-3MB | M3 (x*=0.08) | 47 / 8 | 37 / 7 | 46 / 16 | 40 / 8 |
| v7F-3MB | M0 (x*=0.1) | 37 / 5 | 29 / 7 | 41 / 15 | 25 / 4 |
| v7F-3MB | M1 (x*=0.12) | 47 / 9 | 39 / 9 | 61 / 22 | 42 / 9 |
| v7F-3MB | M2 (x*=0.1) | 46 / 7 | 34 / 8 | 54 / 20 | 36 / 7 |
| v7F-3MB | M3 (x*=0.08) | 49 / 7 | 36 / 8 | 40 / 15 | 40 / 8 |
| v7F-5MB | M0 (x*=0.1) | 32 / 4 | 28 / 6 | 33 / 12 | 23 / 3 |
| v7F-5MB | M1 (x*=0.1) | 45 / 7 | 37 / 8 | 52 / 18 | 37 / 7 |
| v7F-5MB | M2 (x*=0.1) | 42 / 8 | 34 / 7 | 55 / 19 | 38 / 8 |
| v7F-5MB | M3 (x*=0.08) | 53 / 6 | 42 / 6 | 39 / 14 | 40 / 8 |
| v8G-3MB | M0 (x*=0.1) | 36 / 5 | 30 / 6 | 35 / 13 | 24 / 4 |
| v8G-3MB | M1 (x*=0.1) | 43 / 6 | 38 / 8 | 50 / 18 | 34 / 6 |
| v8G-3MB | M2 (x*=0.12) | 51 / 9 | 42 / 9 | 65 / 22 | 43 / 9 |
| v8G-3MB | M3 (x*=0.08) | 45 / 7 | 36 / 8 | 48 / 17 | 40 / 8 |
| v8G-5MB | M0 (x*=0.1) | 37 / 5 | 32 / 4 | 37 / 13 | 24 / 3 |
| v8G-5MB | M1 (x*=0.12) | 50 / 8 | 45 / 8 | 65 / 23 | 42 / 8 |
| v8G-5MB | M2 (x*=0.12) | 51 / 8 | 42 / 8 | 65 / 23 | 42 / 8 |
| v8G-5MB | M3 (x*=0.08) | 50 / 7 | 41 / 7 | 44 / 15 | 41 / 8 |
| v6-big-c5 | M0 (x*=0.1) | 67 / 6 | 53 / 6 | 54 / 13 | 31 / 4 |
| v6-big-c5 | M1 (x*=0.1) | 74 / 8 | 57 / 9 | 65 / 15 | 42 / 8 |
| v6-big-c5 | M2 (x*=0.1) | 74 / 8 | 54 / 7 | 69 / 17 | 43 / 8 |
| v6-big-c5 | M3 (x*=0.08) | 74 / 7 | 58 / 9 | 56 / 14 | 43 / 9 |
| big+ver7 | M0 (x*=0.1) | 68 / 6 | 53 / 7 | 46 / 13 | 69 / 11 |
| big+ver7 | M1 (x*=0.08) | 63 / 5 | 49 / 6 | 32 / 9 | 64 / 9 |
| big+ver7 | M2 (x*=0.1) | 66 / 6 | 47 / 6 | 46 / 13 | 70 / 11 |
| big+ver7 | M3 (x*=0.08) | 67 / 6 | 51 / 6 | 33 / 9 | 71 / 11 |

### three-way at target 10% (correct / not sure / wrong): rate on CORRECT clips, then on WRONG clips (mean of the 5 wrong types)

| model | set | correct clips: correct | not sure | wrong | wrong clips: called correct | not sure | called wrong |
|---|---|---|---|---|---|---|---|
| v5-tiny-3MB | T1c_clean | 61 | 39 | 0 | 17 | 38 | 45 |
| v5-tiny-3MB | T1c_phone_sim | 49 | 50 | 1 | 15 | 45 | 40 |
| v5-tiny-3MB | nn_children_test | 38 | 62 | 0 | 14 | 75 | 12 |
| v7B-3MB | T1c_clean | 46 | 45 | 9 | 8 | 19 | 73 |
| v7B-3MB | T1c_phone_sim | 37 | 51 | 12 | 7 | 22 | 71 |
| v7B-3MB | nn_children_test | 35 | 61 | 4 | 7 | 42 | 50 |
| v7D-3MB | T1c_clean | 45 | 43 | 12 | 8 | 18 | 75 |
| v7D-3MB | T1c_phone_sim | 38 | 46 | 16 | 6 | 20 | 74 |
| v7D-3MB | nn_children_test | 37 | 58 | 5 | 7 | 41 | 52 |
| v7E-3MB | T1c_clean | 46 | 39 | 14 | 8 | 16 | 76 |
| v7E-3MB | T1c_phone_sim | 37 | 47 | 16 | 7 | 17 | 76 |
| v7E-3MB | nn_children_test | 38 | 57 | 5 | 8 | 39 | 54 |
| v7F-3MB | T1c_clean | 42 | 47 | 11 | 6 | 20 | 73 |
| v7F-3MB | T1c_phone_sim | 33 | 54 | 13 | 7 | 20 | 73 |
| v7F-3MB | nn_children_test | 33 | 62 | 5 | 6 | 43 | 51 |
| v7F-5MB | T1c_clean | 49 | 42 | 9 | 7 | 19 | 74 |
| v7F-5MB | T1c_phone_sim | 42 | 47 | 11 | 7 | 18 | 75 |
| v7F-5MB | nn_children_test | 38 | 57 | 4 | 8 | 39 | 53 |
| v8G-3MB | T1c_clean | 43 | 46 | 11 | 7 | 18 | 75 |
| v8G-3MB | T1c_phone_sim | 34 | 53 | 13 | 8 | 18 | 73 |
| v8G-3MB | nn_children_test | 38 | 57 | 5 | 8 | 41 | 51 |
| v8G-5MB | T1c_clean | 49 | 43 | 8 | 7 | 19 | 74 |
| v8G-5MB | T1c_phone_sim | 41 | 49 | 11 | 6 | 20 | 74 |
| v8G-5MB | nn_children_test | 39 | 57 | 4 | 8 | 40 | 52 |
| v6-big-c5 | T1c_clean | 68 | 25 | 7 | 6 | 15 | 79 |
| v6-big-c5 | T1c_phone_sim | 47 | 39 | 13 | 6 | 22 | 72 |
| v6-big-c5 | nn_children_test | 33 | 53 | 14 | 6 | 31 | 64 |
| big+ver7 | T1c_clean | 66 | 17 | 17 | 6 | 9 | 85 |
| big+ver7 | T1c_phone_sim | 47 | 29 | 24 | 5 | 13 | 82 |
| big+ver7 | nn_children_test | 65 | 29 | 6 | 9 | 20 | 71 |

### three-way at target 5% (correct / not sure / wrong): rate on CORRECT clips, then on WRONG clips (mean of the 5 wrong types)

| model | set | correct clips: correct | not sure | wrong | wrong clips: called correct | not sure | called wrong |
|---|---|---|---|---|---|---|---|
| v5-tiny-3MB | T1c_clean | 50 | 50 | 0 | 13 | 42 | 45 |
| v5-tiny-3MB | T1c_phone_sim | 42 | 57 | 1 | 9 | 50 | 40 |
| v5-tiny-3MB | nn_children_test | 23 | 77 | 0 | 6 | 82 | 12 |
| v7B-3MB | T1c_clean | 30 | 61 | 9 | 4 | 23 | 73 |
| v7B-3MB | T1c_phone_sim | 26 | 62 | 12 | 3 | 25 | 71 |
| v7B-3MB | nn_children_test | 20 | 76 | 4 | 3 | 47 | 50 |
| v7D-3MB | T1c_clean | 30 | 58 | 12 | 5 | 21 | 75 |
| v7D-3MB | T1c_phone_sim | 26 | 58 | 16 | 4 | 22 | 74 |
| v7D-3MB | nn_children_test | 23 | 72 | 5 | 3 | 45 | 52 |
| v7E-3MB | T1c_clean | 37 | 49 | 14 | 4 | 20 | 76 |
| v7E-3MB | T1c_phone_sim | 32 | 53 | 16 | 4 | 20 | 76 |
| v7E-3MB | nn_children_test | 24 | 71 | 5 | 4 | 43 | 54 |
| v7F-3MB | T1c_clean | 33 | 57 | 11 | 5 | 22 | 73 |
| v7F-3MB | T1c_phone_sim | 29 | 58 | 13 | 5 | 22 | 73 |
| v7F-3MB | nn_children_test | 24 | 71 | 5 | 4 | 46 | 51 |
| v7F-5MB | T1c_clean | 32 | 59 | 9 | 4 | 22 | 74 |
| v7F-5MB | T1c_phone_sim | 26 | 63 | 11 | 3 | 22 | 75 |
| v7F-5MB | nn_children_test | 23 | 72 | 4 | 3 | 43 | 53 |
| v8G-3MB | T1c_clean | 38 | 51 | 11 | 5 | 20 | 75 |
| v8G-3MB | T1c_phone_sim | 26 | 61 | 13 | 5 | 22 | 73 |
| v8G-3MB | nn_children_test | 24 | 71 | 5 | 4 | 46 | 51 |
| v8G-5MB | T1c_clean | 34 | 58 | 8 | 4 | 22 | 74 |
| v8G-5MB | T1c_phone_sim | 29 | 61 | 11 | 3 | 23 | 74 |
| v8G-5MB | nn_children_test | 25 | 71 | 4 | 3 | 45 | 52 |
| v6-big-c5 | T1c_clean | 58 | 36 | 7 | 4 | 17 | 79 |
| v6-big-c5 | T1c_phone_sim | 30 | 57 | 13 | 4 | 24 | 72 |
| v6-big-c5 | nn_children_test | 20 | 66 | 14 | 2 | 34 | 64 |
| big+ver7 | T1c_clean | 47 | 36 | 17 | 4 | 11 | 85 |
| big+ver7 | T1c_phone_sim | 33 | 43 | 24 | 4 | 14 | 82 |
| big+ver7 | nn_children_test | 48 | 47 | 6 | 5 | 25 | 71 |

### agreement with the owner's ear (188 round-4 speaker clips; correct 27 / close 126 / wrong 35): % accepted as correct, % called wrong

| model | correct: accepted | close: accepted | wrong: accepted | correct: called wrong | close: called wrong | wrong: called wrong | AUC correct vs wrong | v6-style single threshold accepts correct/close/wrong |
|---|---|---|---|---|---|---|---|---|
| v5-tiny-3MB | 78 | 67 | 26 | 0 | 2 | 6 | 0.86 | 78 / 64 / 23 |
| v7B-3MB | 59 | 47 | 9 | 4 | 10 | 37 | 0.82 | 48 / 33 / 3 |
| v7D-3MB | 59 | 44 | 9 | 4 | 12 | 37 | 0.87 | 48 / 31 / 0 |
| v7E-3MB | 59 | 40 | 11 | 4 | 10 | 40 | 0.84 | 52 / 31 / 3 |
| v7F-3MB | 52 | 37 | 11 | 4 | 10 | 34 | 0.86 | 52 / 30 / 3 |
| v7F-5MB | 56 | 40 | 9 | 4 | 10 | 34 | 0.87 | 52 / 22 / 3 |
| v8G-3MB | 67 | 44 | 11 | 4 | 11 | 46 | 0.84 | 48 / 30 / 3 |
| v8G-5MB | 59 | 32 | 9 | 4 | 13 | 37 | 0.84 | 52 / 24 / 3 |
| v6-big-c5 | 56 | 23 | 0 | 19 | 25 | 63 | 0.90 | 74 / 27 / 0 |
| big+ver7 | 59 | 28 | 3 | 7 | 38 | 69 | 0.93 | 78 / 25 / 0 |


## Overnight tiny queue (G to X3)
Machine scores, calibrated M3, accepted / wrong-accepted (percent). Source: `logs/overnight_results.md`, queue `scripts/queue7.py`, status `logs/overnight_status.log`. X4 (extension of X1) was still training at 09:32, est. end 10:37, so it is not in the table. Reference v5 tiny 3MB: T1c 58/17, Chaski 7/6, NNCES 35/11.

| stage | size | T1c clean | T1c phone-sim | Chaski LOSO | NNCES child | top-1 T1c | AC10 (v6 protocol) | ear correct / close / wrong accepted |
|---|---|---|---|---|---|---|---|---|
| F | 3mb | 49 / 7 | 36 / 8 | 40 / 15 | 40 / 8 | 51 | 36 | 52 / 37 / 11 |
| F | 1mb | 43 / 7 | 37 / 7 | 40 / 15 | 32 / 7 | 47 | 29 | 52 / 33 / 11 |
| F | 5mb | 53 / 6 | 42 / 6 | 39 / 14 | 40 / 8 | 50 | 32 | 56 / 40 / 9 |
| G | 1mb | 42 / 7 | 36 / 6 | 35 / 14 | 33 / 7 | 45 | 32 | 59 / 33 / 9 |
| G | 3mb | 45 / 7 | 36 / 8 | 48 / 17 | 40 / 8 | 49 | 36 | 67 / 44 / 11 |
| G | 5mb | 50 / 7 | 41 / 7 | 44 / 15 | 41 / 8 | 54 | 37 | 59 / 32 / 9 |
| H | 5mb | 50 / 6 | 43 / 7 | 39 / 15 | 41 / 8 | 55 | 39 | 59 / 39 / 6 |
| I | 1mb | 41 / 6 | 41 / 6 | 35 / 13 | 28 / 6 | 47 | 30 | 63 / 38 / 9 |
| I | 3mb | 53 / 9 | 43 / 8 | 42 / 16 | 39 / 8 | 54 | 38 | 67 / 44 / 11 |
| I | 5mb | 49 / 7 | 42 / 6 | 39 / 14 | 36 / 6 | 59 | 39 | 59 / 39 / 11 |
| X1 | 1mb | 41 / 6 | 39 / 6 | 37 / 15 | 31 / 7 | 47 | 32 | 63 / 33 / 9 |
| X1 | 3mb | 57 / 9 | 47 / 9 | 49 / 18 | 49 / 10 | 50 | 41 | 67 / 41 / 11 |
| X1 | 5mb | 50 / 6 | 45 / 6 | 36 / 13 | 40 / 7 | 59 | 42 | 52 / 35 / 9 |
| X2 | 1mb | 42 / 7 | 39 / 6 | 41 / 15 | 31 / 7 | 45 | 32 | 63 / 37 / 17 |
| X2 | 3mb | 55 / 9 | 43 / 9 | 46 / 17 | 51 / 11 | 53 | 34 | 70 / 42 / 11 |
| X2 | 5mb | 50 / 6 | 45 / 6 | 39 / 14 | 41 / 7 | 55 | 43 | 59 / 40 / 9 |
| X3 | 1mb | 42 / 7 | 37 / 6 | 42 / 16 | 32 / 7 | 46 | 32 | 63 / 31 / 11 |
| X3 | 3mb | 46 / 8 | 37 / 7 | 43 / 16 | 43 / 8 | 51 | 37 | 70 / 44 / 11 |
| X3 | 5mb | 51 / 7 | 43 / 7 | 36 / 13 | 41 / 8 | 58 | 46 | 48 / 34 / 11 |

Reading: no tiny run moves T1c clean past about 57 or ear-correct past 70, and none reaches the 80% target. X1/X2 3MB have the best T1c and NNCES accept, but their Chaski wrong-accept (17-18) and NNCES wrong-accept (10-11) are over the 10% budget. X1/X2/X3 5MB are the cleaner choice (T1c 50-51 at wrong-accept 6-7, Chaski 13-14, AC10 up to 46). Shipped export is still run F; swapping to a 5MB X run is a one-step `make_export7.py` job if the owner agrees. Not verified: any listening.

## What did not work
- Step count (D), new data (E, F) and narrowband augmentation (G) each changed T1c by at most 2-4 points: the tiny student is capacity/distillation limited near 45-50%.
- Condition detector weak (63%), per-condition thresholds add little. Threshold calibration cannot lift Chaski accept: the limit is separability (consonant plus added vowel).
- ver7 verifier gains child accept (43 -> 71) but loses Chaski accept (56 -> 33).
- ASR on NNCES too slow; US-words set skipped (licence).

## Not verified
Any listening, any real phone microphone, any real child saying an isolated sound, NNCES / early-literacy / L2-ARCTIC phone labels (recogniser- or label-file-based), the letter-name file ordering, on-device speed (CPU ms from spark, 1 thread: 0.7 / 1.4 / 2.1 ms plus 0.25 ms features), early-literacy val/test as a child-held-out test (leaky), and the chaski_flags.json negatives (calibration uses clip-built added-vowel negatives instead).

Files: `export/` (tiny ONNX 1/3/5 MB from run F, thresholds.json, scorer.py, example.py, sids.json), `scripts/`, `preds/`, `logs/`.

## Overnight 2026-12-14/15 (runs G, H, I, X1-X4; machine scores, nobody has listened)
Calibrated M3, 3 MB, accepted / wrong accepted (T1c clean | phone-sim | Chaski LOSO | NNCES children | top-1 T1c). Full text: `logs/overnight_results.md`.
F 49/7 | 36/8 | 40/15 | 40/8 | 51 -- G 45/7 | 36/8 | 48/17 | 40/8 | 49 -- I 53/9 | 43/8 | 42/16 | 39/8 | 54 -- **X1 57/9 | 47/9 | 49/18 | 49/10 | 50** -- X2 55/9 | 43/9 | 46/17 | 51/11 | 53 -- X3 46/8 | 37/7 | 43/16 | 43/8 | 51 -- X4 49/8 | 41/7 | 36/13 | 42/8 | 50 -- v6 big 74/7 | 58/9 | 56/14 | 43/9 | 67.
Verdict: X1 accepts more on clean audio but its wrong-accept is 9 on clean, 18 on phone speakers and 10 on children, against a 10% budget; F is 7 / 15 / 8. Neither meets the budget on Chaski, X1 misses it further. **Default stays F.** Both exported 3 MB (`listener/tiny/F_3mb`, `X1_3mb` on HF, private). No tiny reaches 80% accept. F and X1 saw L2-ARCTIC (CC BY-NC), Hindi letter names (CC BY-NC-SA), early-literacy (doubtful) and the Kaggle phoneme set (GPL-3, origin unknown): research tier until the licence is settled.

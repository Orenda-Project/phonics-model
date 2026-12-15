# Listener v8 big teacher (internal only)

Fine-tune of the v6 teacher c5 (XLSR-300M, 48 outputs plus per-sound verifier) on everything v6 never saw: NNCES child cuts, L2-ARCTIC, early-literacy cuts, phoneme collection, Hindi letter names, plus 35% low-pass (1-3 kHz) and length augmentation. Trained and evaluated on spark; logs `logs/overnight_results.md`, `logs/overnight_status.log`, `logs/manual_eval.log`, calibrations `preds/calib_v8_*.json`.

INTERNAL ONLY: trained on L2-ARCTIC (CC BY-NC), early-literacy (licence doubtful), Hindi letter names (CC BY-NC-SA). Do not ship these weights; use them only as a distillation teacher for internal checks.

All numbers are machine scores, calibrated M3 (per-condition and per-sound thresholds, nominal chosen by grouped CV for held-out wrong-accept <=10%), accepted / wrong-accepted in percent. Chaski is leave-one-speaker-out. Segment k ends at about 2000*(k+1) total steps (T1 = 6000 steps; T2_14 ~ 30000).

| Snapshot | T1c clean | T1c phone-sim | Chaski LOSO | NNCES child | top-1 T1c | ear correct / close / wrong accepted | ear AUC |
|---|---|---|---|---|---|---|---|
| v6 c5 (reference) | 74 / 7 | 58 / 9 | 56 / 14 | 43 / 9 | | 74 / 27 / 0 (coordinator: 63% / 0 of 35) | |
| T1 (6000) | 70 / 5 | 51 / 6 | 46 / 13 | 73 / 12 | 67 | 63 / 25 / 9 | 0.91 |
| T2_3 | 67 / 5 | 53 / 5 | 48 / 12 | 74 / 12 | 68 | 74 / 28 / 6 | 0.93 |
| T2_6 | 68 / 5 | 51 / 6 | 56 / 15 | 72 / 11 | 68 | 74 / 29 / 6 | 0.94 |
| T2_9 | 70 / 6 | 50 / 6 | 54 / 14 | 71 / 11 | 72 | 81 / 25 / 6 | 0.93 |
| T2_12 | 70 / 5 | 51 / 7 | 53 / 15 | 73 / 11 | 72 | 81 / 26 / 6 | 0.93 |
| T2_13 | 71 / 5 | 51 / 6 | 57 / 15 | 72 / 11 | 74 | 74 / 26 / 6 | 0.92 |
| T2_14 (newest read) | 68 / 5 | 51 / 6 | 57 / 16 | 72 / 11 | 72 | 74 / 25 / 6 | 0.92 |

T2_15 was being evaluated at 09:57; see `logs/overnight_results.md` for it and any later round. Letter names: rejected through the v7 pair set (LN negatives), same as v6; the Hindi held-out letter-name test is only in the tiny `extra_test7.py` path, not in this eval.

## Verdict
- Does any snapshot beat v6? No on clean T1c (best 71 vs 74 at wrong-accept 5 vs 7, so a lower error rate but fewer accepted) and no on phone-sim (50-53 vs 58). It ties v6 on Chaski only at higher wrong-accept (15-16 vs 14). It is far better on NNCES children (71-74 vs 43) at 11-12% wrong-accept, a bit over budget. On the ear set it accepts 74-81% of correct clips (v6: 74 in the v7 table, 63 per the coordinator figure; the two differ by calibration style) but accepts 2 of 35 wrong clips where v6 accepted 0.
- Still improving? Flat. From T1 to T2_14 clean T1c moves 70 to 68-71, phone-sim stays 50-53, NNCES 71-74. Only Chaski rose (46 to 53-57) and ear-correct (63 to 74-81, 27 clips, so one clip is 3.7 points). No overfit sign: T1c wrong-accept stayed 5-6 and did not creep up; Chaski and NNCES wrong-accept moved by at most 2-3 points.
- Use: v8 is a useful child-speech teacher (NNCES), not a replacement for v6 on clean T1c. Further rounds at this lr add nothing.

## Not verified
Any listening, any real phone microphone, a real child saying an isolated sound, NNCES / early-literacy / L2-ARCTIC labels (recogniser or label-file based), early-literacy leak (split by filename hash, no speaker ids), ear set is 188 clips (27 correct).

## Upload 2026-12-15
Best snapshot kept for the Hub: T2_12 (T1c 70/5, phone-sim 51/7, Chaski 53/15, NNCES 73/11, top-1 72, ear-correct accepted 81%, wrong 6%): `final.pt`, `verifier.pt`, `calib_v8_T2_12_2000.json` in private `oyekamal/phonics-models/internal/listener_v8_teacher/`. INTERNAL ONLY (non-commercial training data).

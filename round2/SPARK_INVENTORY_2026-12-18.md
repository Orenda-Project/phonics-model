# Spark disk inventory, 2026-12-18

Read-only inventory of everything of ours under `~/kamal` on the shared GPU server. Nothing was deleted or changed while making it.

- Total of ours: **2324 GB** (du says about 2.3 TB). Marked SAFE TO DELETE: **1399 GB**. YOUR CALL: 802 GB. KEEP: 124 GB.
- Disk: 3.7 TB, 90%% full, about 365 GB free. Everything else in the home folder is about 0.8 TB (not listed, not ours).
- Training right now: run Y6 and its queue (rows marked IN USE must stay).
- Already deleted: the cleanup manifest (`round2/DELETED_2026-12-18.tsv`) does not exist on spark, so nothing can be listed from it. `R step5000.ckpt` (a house-rule keeper) is no longer on disk; its .onnx export and takes remain. Checkpoint folders were last touched at 08:05 today, so more checkpoints were probably thinned then (restart runs Yr1 to Yr26 have no step1000 checkpoint on disk, but their .onnx exports exist).
- Scores: 3-draw = vowel heard out of 153 takes and hard-sound takes (m, n, sh, l, y) out of 45; lower is better. Ruler: higher is better. Best speaker now: Y step1000 (99/153, 25/45).

Paths start at `~`. Rows with several paths show the first one and the count.

## 1. Speaker models (checkpoints)

| Name | Path | GB | Modified | What it is | In use | Recommendation | Why |
|---|---|---:|---|---|---|---|---|
| K checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/K/ckpts` | 5.17 | Dec 15 | Speaker model run K. 36 exports (.onnx) kept = 0.93 GB. Older variant. ruler 0.520 (step 9000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| L checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/L/ckpts` | 4.33 | Dec 15 | Speaker model run L. 24 exports (.onnx) kept = 0.62 GB. Older variant. ruler 0.535 (step 6000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr26 checkpoints (500 to 2500) | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr26/ckpts` | 4.31 | Dec 18 | Speaker model run Yr26. 6 exports (.onnx) kept = 0.15 GB. Restart of the best run Y; 3-draw 95/153 vowel heard, 28/45 hard sounds (step 1000); ruler 0.587 (step 1000) | no | SAFE TO DELETE | Losing restart (Yr26_1000 28/45 is worse than Y_1000 25/45). |
| X2 other checkpoints (2000, 4000, 6000, 10000) | `~/kamal/phonics-model/round2/speaker_r10/runs/X2/ckpts/step2000.ckpt (+3 more)` | 3.45 | Dec 16 | Four more checkpoints of run X2. Steps after 8000 got worse on the vowel test. | no | SAFE TO DELETE | Old checkpoints of a finished run; only step8000 is a best. |
| P checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/P/ckpts` | 3.45 | Dec 16 | Speaker model run P. 24 exports (.onnx) kept = 0.62 GB. Older variant. no score logged | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| R checkpoints (2000, 4000, 6000, 8000) | `~/kamal/phonics-model/round2/speaker_r10/runs/R/ckpts (+3 more)` | 3.45 | Dec 15 | Speaker model run R. 26 exports (.onnx) kept = 0.70 GB. Note: step5000.ckpt (house-rule keeper) is no longer on disk; R_5000.onnx and its baked takes are kept. 1-draw 44/51 vowel heard, 14/15 hard sounds (step 5000); ruler 0.535 (step 8000) | no | SAFE TO DELETE | Old run; the R5000 export and bake already exist. |
| W checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/W/ckpts` | 3.45 | Dec 16 | Speaker model run W. 24 exports (.onnx) kept = 0.62 GB. Older variant. 1-draw 40/51 vowel heard, 14/15 hard sounds (step 3000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Q checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Q/ckpts` | 2.60 | Dec 16 | Speaker model run Q. 15 exports (.onnx) kept = 0.39 GB. Older variant. no score logged | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| U checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/U/ckpts` | 2.18 | Dec 16 | Speaker model run U. 18 exports (.onnx) kept = 0.46 GB. Older variant. ruler 0.538 (step 6000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| A checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/A/ckpts` | 1.72 | Dec 15 | Speaker model run A. 12 exports (.onnx) kept = 0.31 GB. Older variant. no score logged | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| G checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/G/ckpts` | 1.72 | Dec 15 | Speaker model run G. 14 exports (.onnx) kept = 0.33 GB. Older variant. ruler 0.444 (step 3000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| X checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/X/ckpts` | 1.72 | Dec 16 | Speaker model run X. 12 exports (.onnx) kept = 0.31 GB. Older variant. 1-draw 39/51 vowel heard, 12/15 hard sounds (step 4000); ruler 0.543 (step 2000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| T checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/T/ckpts` | 1.54 | Dec 16 | Speaker model run T. 12 exports (.onnx) kept = 0.31 GB. Older variant. ruler 0.524 (step 2000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| X2 step8000.ckpt (demo-era speaker) | `~/kamal/phonics-model/round2/speaker_r10/runs/X2/ckpts/step8000.ckpt` | 0.86 | Dec 16 | The X2 model at step 8000, the speaker used in the app until Y. Exports of X2: 35 files, 0.93 GB. 3-draw 112/153 vowel heard, 30/45 hard sounds (step 8000); ruler 0.569 (step 3000) | no | KEEP | House rule: keep X2 step8000. |
| Y step1000.ckpt (BEST speaker) | `~/kamal/phonics-model/round2/speaker_r10/runs/Y/ckpts/step1000.ckpt` | 0.86 | Dec 17 | The best speaker model right now, and the starting point of the current training run (Y6). Exports of Y: 11 files, 0.31 GB. 3-draw 99/153 vowel heard, 25/45 hard sounds (step 1000); ruler 0.591 (step 2000) | IN USE, don't delete | KEEP | Best speaker (Y_1000) = res/BEST_SPEAKER.txt; Y6 warm-starts from it. |
| Y step2000.ckpt | `~/kamal/phonics-model/round2/speaker_r10/runs/Y/ckpts/step2000.ckpt` | 0.86 | Dec 17 | Second checkpoint of run Y. Scored worse than step 1000 (3-draw 110 vs 99). | no | SAFE TO DELETE | Losing checkpoint of the best run; the .onnx export of it is kept. |
| J checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/J/ckpts` | 0.86 | Dec 15 | Speaker model run J. 6 exports (.onnx) kept = 0.15 GB. Older variant. no score logged | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| S checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/S/ckpts` | 0.86 | Dec 15 | Speaker model run S. 9 exports (.onnx) kept = 0.23 GB. Older variant. ruler 0.481 (step 3000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| S2 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/S2/ckpts` | 0.86 | Dec 16 | Speaker model run S2. 9 exports (.onnx) kept = 0.23 GB. Older variant. ruler 0.509 (step 3000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| V2 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/V2/ckpts` | 0.86 | Dec 16 | Speaker model run V2. 6 exports (.onnx) kept = 0.15 GB. Older variant. no score logged | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| V3 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/V3/ckpts` | 0.86 | Dec 16 | Speaker model run V3. 6 exports (.onnx) kept = 0.15 GB. Older variant. no score logged | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Y3 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Y3/ckpts` | 0.86 | Dec 17 | Speaker model run Y3. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 99/153 vowel heard, 27/45 hard sounds (step 1000); ruler 0.588 (step 1000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Y4 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Y4/ckpts` | 0.86 | Dec 17 | Speaker model run Y4. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 96/153 vowel heard, 28/45 hard sounds (step 1000); ruler 0.586 (step 2000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Y5 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Y5/ckpts` | 0.86 | Dec 17 | Speaker model run Y5. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 103/153 vowel heard, 29/45 hard sounds (step 1000); ruler 0.580 (step 1000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Y6 step500.ckpt (training now) | `~/kamal/phonics-model/round2/speaker_r10/runs/Y6/ckpts` | 0.86 | Dec 18 | Run being trained right now (started 10:40 today, data = Y with 25% of the VCTK sentences). | IN USE, don't delete | KEEP | IN USE: do not delete. |
| Yr1 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr1/ckpts` | 0.86 | Dec 17 | Speaker model run Yr1. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 102/153 vowel heard, 26/45 hard sounds (step 1000); ruler 0.585 (step 1000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr10 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr10/ckpts` | 0.86 | Dec 18 | Speaker model run Yr10. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 95/153 vowel heard, 26/45 hard sounds (step 1000); ruler 0.590 (step 2000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr11 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr11/ckpts` | 0.86 | Dec 18 | Speaker model run Yr11. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 101/153 vowel heard, 27/45 hard sounds (step 1000); ruler 0.585 (step 2000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr12 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr12/ckpts` | 0.86 | Dec 18 | Speaker model run Yr12. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 101/153 vowel heard, 25/45 hard sounds (step 1000); ruler 0.593 (step 2000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr13 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr13/ckpts` | 0.86 | Dec 18 | Speaker model run Yr13. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 98/153 vowel heard, 28/45 hard sounds (step 1000); ruler 0.589 (step 1000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr14 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr14/ckpts` | 0.86 | Dec 18 | Speaker model run Yr14. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 103/153 vowel heard, 29/45 hard sounds (step 1000); ruler 0.595 (step 2000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr15 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr15/ckpts` | 0.86 | Dec 18 | Speaker model run Yr15. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 96/153 vowel heard, 29/45 hard sounds (step 1000); ruler 0.589 (step 2000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr16 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr16/ckpts` | 0.86 | Dec 18 | Speaker model run Yr16. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 103/153 vowel heard, 27/45 hard sounds (step 1000); ruler 0.595 (step 2000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr17 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr17/ckpts` | 0.86 | Dec 18 | Speaker model run Yr17. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 108/153 vowel heard, 26/45 hard sounds (step 1000); ruler 0.585 (step 2000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr18 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr18/ckpts` | 0.86 | Dec 18 | Speaker model run Yr18. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 100/153 vowel heard, 27/45 hard sounds (step 1000); ruler 0.586 (step 2000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr19 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr19/ckpts` | 0.86 | Dec 18 | Speaker model run Yr19. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 102/153 vowel heard, 25/45 hard sounds (step 1000); ruler 0.592 (step 2000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr2 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr2/ckpts` | 0.86 | Dec 17 | Speaker model run Yr2. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 103/153 vowel heard, 28/45 hard sounds (step 1000); ruler 0.596 (step 2000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr20 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr20/ckpts` | 0.86 | Dec 18 | Speaker model run Yr20. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 104/153 vowel heard, 29/45 hard sounds (step 1000); ruler 0.581 (step 2000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr21 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr21/ckpts` | 0.86 | Dec 18 | Speaker model run Yr21. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 102/153 vowel heard, 28/45 hard sounds (step 1000); ruler 0.592 (step 2000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr22 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr22/ckpts` | 0.86 | Dec 18 | Speaker model run Yr22. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 105/153 vowel heard, 29/45 hard sounds (step 1000); ruler 0.584 (step 1000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr23 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr23/ckpts` | 0.86 | Dec 18 | Speaker model run Yr23. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 108/153 vowel heard, 31/45 hard sounds (step 2000); ruler 0.589 (step 1000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr24 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr24/ckpts` | 0.86 | Dec 18 | Speaker model run Yr24. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 108/153 vowel heard, 30/45 hard sounds (step 1000); ruler 0.601 (step 2000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr25 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr25/ckpts` | 0.86 | Dec 18 | Speaker model run Yr25. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 105/153 vowel heard, 30/45 hard sounds (step 1000); ruler 0.588 (step 1000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr3 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr3/ckpts` | 0.86 | Dec 17 | Speaker model run Yr3. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 104/153 vowel heard, 28/45 hard sounds (step 1000); ruler 0.592 (step 2000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr4 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr4/ckpts` | 0.86 | Dec 17 | Speaker model run Yr4. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 102/153 vowel heard, 29/45 hard sounds (step 1000); ruler 0.585 (step 2000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr5 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr5/ckpts` | 0.86 | Dec 17 | Speaker model run Yr5. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 96/153 vowel heard, 29/45 hard sounds (step 1000); ruler 0.587 (step 1000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr6 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr6/ckpts` | 0.86 | Dec 17 | Speaker model run Yr6. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 105/153 vowel heard, 30/45 hard sounds (step 2000); ruler 0.594 (step 2000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr7 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr7/ckpts` | 0.86 | Dec 17 | Speaker model run Yr7. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 101/153 vowel heard, 29/45 hard sounds (step 1000); ruler 0.583 (step 2000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr8 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr8/ckpts` | 0.86 | Dec 17 | Speaker model run Yr8. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 101/153 vowel heard, 29/45 hard sounds (step 1000); ruler 0.589 (step 2000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| Yr9 checkpoints | `~/kamal/phonics-model/round2/speaker_r10/runs/Yr9/ckpts` | 0.86 | Dec 17 | Speaker model run Yr9. 6 exports (.onnx) kept = 0.15 GB. Restart of Y. 3-draw 98/153 vowel heard, 28/45 hard sounds (step 1000); ruler 0.587 (step 2000) | no | SAFE TO DELETE | Checkpoints of a losing variant; its .onnx exports are kept. |
| alba base voice (starting model) | `~/kamal/phonics-model/ckpt/en/en_GB/alba` | 0.76 | Dec 11 | Public base voice every speaker run started from. | no | KEEP | House rule: keep the alba base. |
| R step5000.ckpt | `~/kamal/phonics-model/round2/speaker_r10/runs/R/ckpts/step5000.ckpt` | 0.00 | Dec 15 | Checkpoint the house rules said to keep. Not on disk now (probably removed in this morning's cleanup, whose manifest file does not exist). R_5000.onnx and bake R5000 are still there. | no | KEEP | ALREADY DELETED (not on disk). Nothing to tick. |
| B checkpoints (none left) | `~/kamal/phonics-model/round2/speaker_r10/runs/B/ckpts` | 0.00 | Dec 15 | Speaker model run B. 0 exports (.onnx) kept = 0.00 GB. The checkpoint folder is empty or missing. no score logged | no | KEEP | Nothing to delete here; exports kept. |
| C checkpoints (none left) | `~/kamal/phonics-model/round2/speaker_r10/runs/C/ckpts` | 0.00 | Dec 15 | Speaker model run C. 3 exports (.onnx) kept = 0.08 GB. The checkpoint folder is empty or missing. no score logged | no | KEEP | Nothing to delete here; exports kept. |
| H checkpoints (none left) | `~/kamal/phonics-model/round2/speaker_r10/runs/H/ckpts` | 0.00 | Dec 15 | Speaker model run H. 0 exports (.onnx) kept = 0.00 GB. The checkpoint folder is empty or missing. no score logged | no | KEEP | Nothing to delete here; exports kept. |
| N checkpoints (none left) | `~/kamal/phonics-model/round2/speaker_r10/runs/N/ckpts` | 0.00 | Dec 15 | Speaker model run N. 0 exports (.onnx) kept = 0.00 GB. The checkpoint folder is empty or missing. no score logged | no | KEEP | Nothing to delete here; exports kept. |
| V1 checkpoints (none left) | `~/kamal/phonics-model/round2/speaker_r10/runs/V1/ckpts` | 0.00 | Dec 16 | Speaker model run V1. 3 exports (.onnx) kept = 0.08 GB. The checkpoint folder is empty or missing. no score logged | no | KEEP | Nothing to delete here; exports kept. |
| KB checkpoints (none left) | `~/kamal/phonics-model/round2/speaker_r10/runs/KB/ckpts` | 0.00 | Dec 16 | Speaker model run KB. 0 exports (.onnx) kept = 0.00 GB. The checkpoint folder is empty or missing. no score logged | no | KEEP | Nothing to delete here; exports kept. |
| M checkpoints (none left) | `~/kamal/phonics-model/round2/speaker_r10/runs/M/ckpts` | 0.00 | Dec 15 | Speaker model run M. 0 exports (.onnx) kept = 0.00 GB. The checkpoint folder is empty or missing. no score logged | no | KEEP | Nothing to delete here; exports kept. |

## 2. Speaker bakes, takes and exports

| Name | Path | GB | Modified | What it is | In use | Recommendation | Why |
|---|---|---:|---|---|---|---|---|
| exports/ (170 .onnx files and their json) | `~/kamal/phonics-model/round2/speaker_r10/exports` | 11.92 | Dec 18 | Every speaker export: A..Yr26 (about 77 MB each), plus int8 and fixed-noise versions. | no | KEEP | House rule: keep every .onnx export. |
| res/ruler (115 folders) | `~/kamal/phonics-model/round2/speaker_r10/res/ruler` | 1.71 | Dec 18 | Ruler scores and audio for every export tested. | no | KEEP | Generated audio and test results. |
| res/vow (620 folders) | `~/kamal/phonics-model/round2/speaker_r10/res/vow` | 1.27 | Dec 18 | Vowel-test takes for every export (3 voices x 3 draws). | no | KEEP | Generated audio and test results. |
| res/ other takes and critic tables | `~/kamal/phonics-model/round2/speaker_r10/res` | 1.01 | Dec 16 | Folders like A1000_iso_v03, K*, sweeps, critic_*.tsv. Remainder of res/. | no | KEEP | Generated audio and score tables. |
| bake/R5000_v03 | `~/kamal/phonics-model/round2/speaker_r10/res/bake/R5000_v03` | 0.12 | Dec 16 | Takes from R step5000 in another voice (v03). | no | KEEP | Generated audio: keep. Tiny. |
| bake/R5000fix_p228 | `~/kamal/phonics-model/round2/speaker_r10/res/bake/R5000fix_p228` | 0.10 | Dec 16 | Takes from R step5000 with fixed noise. 25 right, 18 not sure, 4 wrong. | no | KEEP | Generated audio: keep. Tiny. |
| bake/R5000_p228 | `~/kamal/phonics-model/round2/speaker_r10/res/bake/R5000_p228` | 0.10 | Dec 16 | Takes from R step5000. 27 right, 17 not sure, 3 wrong. | no | KEEP | Generated audio: keep. Tiny. |
| bake/U2000_p228 | `~/kamal/phonics-model/round2/speaker_r10/res/bake/U2000_p228` | 0.09 | Dec 16 | Takes from run U step2000. | no | KEEP | Generated audio: keep. Tiny. |
| bake/X2_8000fix_p228 | `~/kamal/phonics-model/round2/speaker_r10/res/bake/X2_8000fix_p228` | 0.08 | Dec 17 | Takes baked from X2 step8000. 28 right, 15 not sure, 4 wrong. | no | KEEP | Generated audio: keep. Tiny. |
| bake/Y_1000fix_p228 | `~/kamal/phonics-model/round2/speaker_r10/res/bake/Y_1000fix_p228` | 0.07 | Dec 17 | DEMO model takes (res/bake/BEST points here). Judged by the small listener: 28 right, 17 not sure, 2 wrong. | no | KEEP | Generated audio: keep. Tiny. |
| bake/Y6_500fix_p228 (being made now) | `~/kamal/phonics-model/round2/speaker_r10/res/bake/Y6_500fix_p228` | 0.00 | Dec 18 | Takes from the current training run; a bake job is writing it right now. | IN USE, don't delete | KEEP | IN USE: being written. |

## 3. Listener models

| Name | Path | GB | Modified | What it is | In use | Recommendation | Why |
|---|---|---:|---|---|---|---|---|
| listener_v8 T2_1 to T2_15 (15 runs) | `~/kamal/phonics-model/round2/listener_v8/runs/T2_1 (+14 more)` | 141.00 | Dec 14 to 15 | Fifteen v8 training runs at 9.4 GB each. | no | SAFE TO DELETE | Losing variants of an older listener generation. |
| listener_v8 dry_* runs (16) | `~/kamal/phonics-model/round2/listener_v8/runs/dry_T2_1 (+15 more)` | 75.00 | Dec 14 to 15 | Dry-run copies, 4.7 GB each. | no | SAFE TO DELETE | Dry runs; fully rebuildable. |
| listener_v8 T1 run | `~/kamal/phonics-model/round2/listener_v8/runs/T1` | 10.58 | Dec 15 | Older listener (v8) first training run, large checkpoints. | no | SAFE TO DELETE | Older generation; not the best (X1 is). |
| listener_v6 runs (c0 to c5 etc.) | `~/kamal/phonics-model/round2/listener_v6/runs` | 6.96 | Dec 12 | Older listener checkpoints, 1.2 GB each. | no | SAFE TO DELETE | Old checkpoints of a superseded generation. |
| listener_v4 v5/runs | `~/kamal/phonics-model/round2/listener_v4/v5/runs` | 5.65 | Dec 12 | Listener v5 runs. | no | SAFE TO DELETE | Old generation checkpoints. |
| listener_v4 work | `~/kamal/phonics-model/round2/listener_v4/work` | 3.11 | Dec 11 | Working files of listener v4. | no | SAFE TO DELETE | Old generation working files. |
| listener (first round) hf_home | `~/kamal/phonics-model/round2/listener/hf_home` | 2.03 | Dec 11 | Downloaded base models (wav2vec2, hubert, wavlm). | no | SAFE TO DELETE | Re-downloadable caches. |
| listener_v7/work loose files | `~/kamal/phonics-model/round2/listener_v7/work` | 1.62 | Dec 15 | Loose files directly in work/ (features and tables, not itemised). | no | YOUR CALL | Not checked file by file; probably rebuildable. |
| listener (first round) other files | `~/kamal/phonics-model/round2/listener` | 1.62 | Dec 12 | Embeddings (.npy), model_best.pt, results, scripts. | no | YOUR CALL | model_best.pt may still be a base for old comparisons. |
| listener_v4 runs | `~/kamal/phonics-model/round2/listener_v4/runs` | 1.24 | Dec 12 | Listener v4 run folders. | no | SAFE TO DELETE | Old generation checkpoints. |
| listener_v6 export | `~/kamal/phonics-model/round2/listener_v6/export` | 1.17 | Dec 12 | v6 exports including .onnx. | no | KEEP | Keep every .onnx export. |
| listener_v4 hf_home | `~/kamal/phonics-model/round2/listener_v4/hf_home` | 1.13 | Dec 11 | Downloaded base model cache. | no | SAFE TO DELETE | Re-downloadable cache. |
| listener_v4 other | `~/kamal/phonics-model/round2/listener_v4` | 1.05 | Dec 12 | Rest of listener_v4 (exports, tables). | no | YOUR CALL | Not itemised. |
| listener_v8 other (preds, logs, v8_* small runs) | `~/kamal/phonics-model/round2/listener_v8` | 0.50 | Dec 15 | Predictions, logs, scripts and tiny runs. | no | KEEP | Small. |
| listener_v7 runs, export, preds | `~/kamal/phonics-model/round2/listener_v7/runs (+2 more)` | 0.31 | Dec 18 | Runs of v7 (A to X4, 12 MB each), exports (1, 3, 5 MB onnx) and predictions. | no | KEEP | Small; includes the .onnx exports. |
| listener_v7/work other exp folders (I, G, F, E, D, X2 to X4) | `~/kamal/phonics-model/round2/listener_v7/work/exp*` | 0.10 | Dec 15 | Small listener experiments with their exports, about 9 MB each. | no | KEEP | Tiny, and they hold .onnx exports. |
| listener v9all final (+ v9 runs and exports) | `~/kamal/phonics-model/round2/listener_v9` | 0.05 | Dec 18 | Latest listener generation: v9all (trained 6000 steps) and v9clean, 3 and 5 MB exports. Scored below X1. | no | KEEP | House rule: keep v9all final; the whole folder is only 50 MB. |
| listener X1 3 MB (BEST listener) | `~/kamal/phonics-model/round2/listener_v7/work/expX1` | 0.01 | Dec 15 | The chosen listener: listener_v7_tiny_3mb.onnx from run X1. Scored 57/9 on the main test (right accepted/wrong accepted). | no | KEEP | BEST_LISTENER.txt points here. |

## 4. Datasets, caches and older rounds

| Name | Path | GB | Modified | What it is | In use | Recommendation | Why |
|---|---|---:|---|---|---|---|---|
| Piper caches of 54 old runs (runs/*/cache) | `~/kamal/phonics-model/round2/speaker_r10/runs/A/cache (+53 more)` | 879.08 | Dec 15 to 18 | Pre-computed training data (about 16 to 20 GB per run, one per run folder). | no | SAFE TO DELETE | Rebuilt automatically when a run starts; biggest single saving. |
| speaker_piper runs r2a, r2b, r2x | `~/kamal/phonics-model/round2/speaker_piper/runs/r2a (+2 more)` | 27.10 | Dec 12 | Three older Piper training runs (9.8, 9.8, 7.5 GB). | no | SAFE TO DELETE | Old checkpoints of an earlier round. |
| phonics-model/data/kaggle | `~/kamal/phonics-model/data` | 19.43 | Dec 14 | Early-literacy screening dataset from Kaggle. | no | KEEP | Dataset. |
| speaker_r10/data/vctk | `~/kamal/phonics-model/round2/speaker_r10/data/vctk` | 10.94 | Dec 15 | VCTK voice recordings (CC BY 4.0), the main training data. | no | KEEP | Dataset. |
| round1 runs A and B | `~/kamal/phonics-model/round1/runs` | 10.56 | Dec 11 | Round 1 speaker training runs. | no | YOUR CALL | Round 1 is old; superseded by round 2 but is the oldest record. |
| speaker_r9 ck (vocoder checkpoints) | `~/kamal/phonics-model/round2/speaker_r9/ck` | 9.95 | Dec 15 | Round 9 tiny-vocoder checkpoints (j9int.pt etc.). | no | SAFE TO DELETE | Old checkpoints of an earlier round. |
| speaker_r7 pretrained (BigVGAN) | `~/kamal/phonics-model/round2/speaker_r7/pretrained` | 7.78 | Dec 12 | Downloaded public BigVGAN vocoders. | no | SAFE TO DELETE | Public models; re-downloadable. |
| .venv-piper + .uv-python + ext (piper source) | `~/kamal/phonics-model/.venv-piper (+2 more)` | 6.65 | Dec 11 | The Python environment and Piper source the training run uses. | IN USE, don't delete | KEEP | IN USE (likely): the running training uses this Python and Piper source. |
| .venv-a | `~/kamal/phonics-model/.venv-a` | 6.28 | Dec 12 | Python environment (analysis). | no | YOUR CALL | Rebuildable but slow to rebuild; may be used by critic scripts. |
| .venv-h | `~/kamal/phonics-model/.venv-h` | 6.11 | Dec 15 | Python environment (harvest/listener). | no | YOUR CALL | Rebuildable but slow to rebuild. |
| Y6 cache (training now) | `~/kamal/phonics-model/round2/speaker_r10/runs/Y6/cache` | 5.19 | Dec 18 | Cache of the run training right now. | IN USE, don't delete | KEEP | IN USE: do not delete. |
| e0-mech (early mechanism test) | `~/kamal/phonics-model/e0-mech` | 4.39 | Dec 11 | First experiment run (4.1 GB) and its torch cache. | no | YOUR CALL | Early experiment; keep the export (0.06 GB) if you want it. |
| round1 critic_v2, seedvc, torch-home, other | `~/kamal/phonics-model/round1` | 4.24 | Dec 12 | Critic cache (2.3 GB), voice conversion (1.4 GB), torch cache (0.4 GB), synth and data. | no | YOUR CALL | Mostly rebuildable; not itemised. |
| speaker_tiny data | `~/kamal/phonics-model/round2/speaker_tiny/data` | 3.58 | Dec 12 | Prepared data for the tiny speaker. | no | KEEP | Dataset. |
| speaker_r8 ck | `~/kamal/phonics-model/round2/speaker_r8/ck` | 3.36 | Dec 14 | Round 8 checkpoints. | no | SAFE TO DELETE | Old checkpoints of an earlier round. |
| hf-cache (phone recogniser wav2vec2, whisper) | `~/kamal/phonics-model/hf-cache` | 3.35 | Dec 15 | Model cache incl. the wav2vec2 phone recogniser used by every critic. | no | KEEP | Needed by the phone critic. |
| .pipcache | `~/kamal/phonics-model/.pipcache` | 3.29 | Dec 11 | pip download cache. | no | SAFE TO DELETE | Rebuildable. |
| speaker_r5 ck | `~/kamal/phonics-model/round2/speaker_r5/ck` | 3.11 | Dec 12 | Round 5 vocoder checkpoints. | no | SAFE TO DELETE | Old checkpoints of an earlier round. |
| speaker_r5 data, audio, pylib | `~/kamal/phonics-model/round2/speaker_r5` | 2.89 | Dec 12 | Data (2.5 GB), audio, python libs. | no | KEEP | Dataset and audio. |
| round2/voices (seedvc checkpoints, piper voices) | `~/kamal/phonics-model/round2/voices` | 2.86 | Dec 12 | Voice conversion models (1.4 GB), piper voices (0.8 GB), raw and converted audio. | no | YOUR CALL | Models can be re-downloaded; converted audio should stay. |
| harvest (collected audio) | `~/kamal/phonics-model/harvest` | 2.77 | Dec 15 | Audio collected from the web and clips (audio, r2, video). | no | KEEP | Collected data. |
| speaker_r10/data/mix (wavs + tables) | `~/kamal/phonics-model/round2/speaker_r10/data/mix` | 2.73 | Dec 18 | The mixed training set used by Y6 right now. | IN USE, don't delete | KEEP | IN USE (training reads it). |
| speaker_tiny libri (LibriTTS) | `~/kamal/phonics-model/round2/speaker_tiny/libri` | 2.56 | Dec 11 | Public LibriTTS dataset. | no | YOUR CALL | Re-downloadable dataset. |
| round1 exports | `~/kamal/phonics-model/round1/exports` | 2.37 | Dec 11 | Round 1 exports. | no | KEEP | Keep every .onnx export. |
| speaker_piper runs r6bg, r6bg2 | `~/kamal/phonics-model/round2/speaker_piper/runs/r6bg (+1 more)` | 2.05 | Dec 12 | Two small Piper runs. | no | SAFE TO DELETE | Old checkpoints. |
| speaker_piper exports + base_xlow | `~/kamal/phonics-model/round2/speaker_piper/exports (+1 more)` | 1.90 | Dec 12 | Exports (0.5 GB) and the Spanish base voice (1.4 GB). | no | KEEP | Keep exports; base is small enough to keep. |
| vcreview (voice-conversion review) | `~/kamal/phonics-model/vcreview` | 1.82 | Dec 11 | Voice-converted audio for review. | no | KEEP | Generated audio. |
| vctk_cuts, vc_aug, aug_safe | `~/kamal/phonics-model/round2/vctk_cuts (+2 more)` | 1.78 | Dec 15 | Cut-out consonant clips and converted voices used for training. | no | KEEP | Generated audio / datasets. |
| critic and critic_v2 (cache and tables) | `~/kamal/phonics-model/critic` | 1.67 | Dec 11 | Critic caches and score tables for round 1. | no | YOUR CALL | Probably rebuildable, not checked. |
| speaker_tiny critic cache + rest | `~/kamal/phonics-model/round2/speaker_tiny/critic` | 1.65 | Dec 14 | Critic cache (0.8 GB) and other files, exports. | no | YOUR CALL | Mixed content, not itemised. |
| webharvest venv | `~/kamal/phonics-model/webharvest/venv` | 1.50 | Dec 11 | Python environment of the web collector. | no | SAFE TO DELETE | Rebuildable environment. |
| phonics-model small items (ckpt, voices, refdata, hf_stage, rest) | `~/kamal/phonics-model/refdata` | 1.00 | Dec 15 | ckpt/alba base (counted under run table), voices, refdata, hf_stage, ext and loose files. | no | KEEP | Small. |
| small round2 folders (speaker_r4, r6, crosstest, reviews, data) | `~/kamal/phonics-model/round2/speaker_r4 (+4 more)` | 0.95 | Dec 12 | Round 4 and 6, cross-tests, reviews and small tables. | no | KEEP | Small. |
| whisper-cache | `~/kamal/phonics-model/whisper-cache` | 0.66 | Dec 11 | Downloaded speech recogniser. | no | SAFE TO DELETE | Re-downloadable. |
| speaker_r9 audio | `~/kamal/phonics-model/round2/speaker_r9/audio` | 0.16 | Dec 15 | Test audio. | no | KEEP | Generated audio. |
| speaker_r7 other | `~/kamal/phonics-model/round2/speaker_r7` | 0.15 | Dec 12 | Small leftovers. | no | KEEP | Small. |
| .venv-pm | `~/kamal/phonics-model/.venv-pm` | 0.11 | Dec 11 | Small Python environment. | no | SAFE TO DELETE | Rebuildable and tiny. |
| speaker_r8 audio and listening files | `~/kamal/phonics-model/round2/speaker_r8` | 0.10 | Dec 14 | Audio. | no | KEEP | Generated audio. |
| round2 other (logs, scripts in speaker_r10, README) | `~/kamal/phonics-model/round2/speaker_r10/logs` | 0.10 | Dec 18 | Logs, scripts, queue state. | IN USE, don't delete | KEEP | Needed by the running queue. |
| webharvest clips and raw | `~/kamal/phonics-model/webharvest` | 0.08 | Dec 12 | Collected clips. | no | KEEP | Collected data. |

## 5. Other projects under ~/kamal

| Name | Path | GB | Modified | What it is | In use | Recommendation | Why |
|---|---|---:|---|---|---|---|---|
| video-studio model minimax-h3 | `~/kamal/video-studio/models/minimax-h3` | 134.16 | Dec 3 to 7 | Downloaded public video model weights. | no | YOUR CALL | Re-downloadable; project untouched since Dec 8. |
| video-studio model wan22-i2v-a14b | `~/kamal/video-studio/models/wan22-i2v-a14b` | 117.54 | Dec 3 to 7 | Downloaded public video model weights. | no | YOUR CALL | Re-downloadable; project untouched since Dec 8. |
| molde runs r5* (about 7.6 GB each) | `~/kamal/molde/runs/r5a-n` | 74.60 | Nov 27 | All the r5* experiment runs (r5a, r5b, r5c ...). | no | YOUR CALL | Experiment checkpoints; best one may be needed. |
| tts-zoo hf_home (TTS model downloads) | `~/kamal/tts-zoo/hf_home` | 70.54 | Dec 10 | Many downloaded public speech models (higgs, index-tts2, cosyvoice, s2-pro). | no | YOUR CALL | Re-downloadable; comparison finished Dec 11. |
| video-studio other models | `~/kamal/video-studio/models` | 50.74 | Dec 7 | Remaining downloaded models. | no | YOUR CALL | Re-downloadable; not itemised. |
| video-studio model ltx23 | `~/kamal/video-studio/models/ltx23` | 43.91 | Dec 3 to 7 | Downloaded public video model weights. | no | YOUR CALL | Re-downloadable; project untouched since Dec 8. |
| video-studio model ltx23-diffusers | `~/kamal/video-studio/models/ltx23-diffusers` | 43.90 | Dec 3 to 7 | Downloaded public video model weights. | no | YOUR CALL | Re-downloadable; project untouched since Dec 8. |
| video-studio model longcat-avatar | `~/kamal/video-studio/models/longcat-avatar` | 34.82 | Dec 3 to 7 | Downloaded public video model weights. | no | YOUR CALL | Re-downloadable; project untouched since Dec 8. |
| video-studio model wan22-ti2v-5b | `~/kamal/video-studio/models/wan22-ti2v-5b` | 31.85 | Dec 3 to 7 | Downloaded public video model weights. | no | YOUR CALL | Re-downloadable; project untouched since Dec 8. |
| video-studio model z-image-turbo | `~/kamal/video-studio/models/z-image-turbo` | 30.59 | Dec 3 to 7 | Downloaded public video model weights. | no | YOUR CALL | Re-downloadable; project untouched since Dec 8. |
| video-studio model ltx2-text-encoder | `~/kamal/video-studio/models/ltx2-text-encoder` | 22.74 | Dec 3 to 7 | Downloaded public video model weights. | no | YOUR CALL | Re-downloadable; project untouched since Dec 8. |
| video-studio model longcat-base | `~/kamal/video-studio/models/longcat-base` | 21.66 | Dec 3 to 7 | Downloaded public video model weights. | no | YOUR CALL | Re-downloadable; project untouched since Dec 8. |
| molde runs r4-qwen35-2b | `~/kamal/molde/runs/r4-qwen35-2b` | 21.05 | Nov 26 | Molde training run (Qwen 2B). | no | YOUR CALL | Training checkpoints; keep the shipped one. |
| sound-garden-listen gauntlet | `~/kamal/sound-garden-listen/gauntlet` | 19.91 | Dec 4 | Test outputs of the listener gauntlet. | no | YOUR CALL | Generated test data. |
| sound-garden-voice bakeoff | `~/kamal/sound-garden-voice/bakeoff` | 19.72 | Dec 8 | Voice bake-off generated audio. | no | KEEP | Generated audio. |
| sound-garden-voice hf_home | `~/kamal/sound-garden-voice/hf_home` | 19.11 | Dec 11 | Downloaded model cache. | no | SAFE TO DELETE | Re-downloadable. |
| molde runs r4 | `~/kamal/molde/runs/r4` | 15.83 | Nov 26 | Molde r4 training run. | no | YOUR CALL | Training checkpoints. |
| tts-zoo uv_cache | `~/kamal/tts-zoo/uv_cache` | 15.43 | Dec 9 | Package download cache. | no | SAFE TO DELETE | Rebuildable. |
| sound-garden-images hf | `~/kamal/sound-garden-images/hf` | 15.13 | Dec 1 | Downloaded image model cache. | no | SAFE TO DELETE | Re-downloadable. |
| sound-garden-ci tmp | `~/kamal/sound-garden-ci/tmp` | 14.78 | Dec 15 | Temporary files. | no | SAFE TO DELETE | Temporary. |
| sound-garden-r4 venvs + torch_home | `~/kamal/sound-garden-r4/venv (+2 more)` | 12.58 | Dec 10 | Two Python environments and torch cache. | no | SAFE TO DELETE | Rebuildable. |
| sound-garden-listen venv + venv-train | `~/kamal/sound-garden-listen/venv (+1 more)` | 11.38 | Dec 9 | Python environments. | no | SAFE TO DELETE | Rebuildable. |
| sound-garden-listen hf_home | `~/kamal/sound-garden-listen/hf_home` | 11.21 | Dec 9 | Downloaded model cache. | no | SAFE TO DELETE | Re-downloadable. |
| sound-garden-voice venv + cache | `~/kamal/sound-garden-voice/venv (+1 more)` | 10.30 | Dec 9 | Python environment and cache. | no | SAFE TO DELETE | Rebuildable. |
| vc-zoo repos | `~/kamal/vc-zoo/repos` | 8.07 | Dec 11 | Cloned voice-conversion projects. | no | YOUR CALL | Re-clonable. |
| sound-garden-listen data, results, other | `~/kamal/sound-garden-listen/data (+5 more)` | 7.27 | Nov 30 | Datasets and results. | no | KEEP | Datasets. |
| video-studio venv | `~/kamal/video-studio/venv` | 6.87 | Dec 3 | Python environment. | no | SAFE TO DELETE | Rebuildable. |
| vc-zoo hf, torch, zenv, other | `~/kamal/vc-zoo/hf (+4 more)` | 6.61 | Dec 11 | Model and package caches. | no | SAFE TO DELETE | Re-downloadable. |
| molde export-2b-partial, export-g-ep2, init-r3 | `~/kamal/molde/export-2b-partial (+2 more)` | 6.28 | Nov 26 | Model exports and an init checkpoint. | no | YOUR CALL | Exports: keep if still used. |
| molde venv | `~/kamal/molde/venv` | 5.40 | Nov 25 | Python environment. | no | SAFE TO DELETE | Rebuildable. |
| molde hf | `~/kamal/molde/hf` | 4.79 | Nov 27 | Downloaded model cache. | no | SAFE TO DELETE | Re-downloadable. |
| sound-garden-listen cache | `~/kamal/sound-garden-listen/cache` | 4.49 | Dec 3 | Feature cache. | no | SAFE TO DELETE | Rebuildable. |
| coach (offline coach model cache) | `~/kamal/coach/hf` | 4.26 | Nov 26 | Downloaded model files for the offline teacher coach. | no | YOUR CALL | Re-downloadable; may be wanted for the coach project. |
| sound-garden-images tmp + pipcache | `~/kamal/sound-garden-images/tmp (+1 more)` | 4.07 | Dec 3 | Temporary files and pip cache. | no | SAFE TO DELETE | Rebuildable. |
| sound-garden-ci work | `~/kamal/sound-garden-ci/work` | 3.12 | Dec 15 | Working files. | no | YOUR CALL | Not checked. |
| tts-zoo envs, repos, other | `~/kamal/tts-zoo/envs (+3 more)` | 1.94 | Dec 11 | Python environments and code. | no | SAFE TO DELETE | Rebuildable. |
| small folders, each under 0.6 GB (17 items) | `~/kamal/bin (+16 more)` | 1.85 | Dec 7 to 15 | sound-garden-carrier; bar; rcspec; seedvc-extra; sound-garden-fix2; bin; sound-garden-pending; sound-garden-fix3; ytenv; teemu-ad-voice; sound-garden-r3; sound-garden-phoneme; sv.zip and logs; vc-phon; kidnook; sound-garden-r2; wm, human-ak2, fbref, sound-garden-factory | no | KEEP | Small. |
| molde other (train, failhunt, llama-src, node) | `~/kamal/molde/train` | 1.55 | Nov 27 | Code and test files. | no | KEEP | Small. |
| sound-garden-ci cache, tools, logs | `~/kamal/sound-garden-ci/cache (+3 more)` | 1.51 | Dec 15 | Cache and tools. | no | SAFE TO DELETE | Rebuildable. |
| video-studio out, repo, cache, in | `~/kamal/video-studio/out (+3 more)` | 1.44 | Dec 7 | Generated video output (0.39 GB), code, inputs. | no | KEEP | Generated output. |
| seed-vc-space | `~/kamal/seed-vc-space` | 1.38 | Dec 8 | Voice-conversion workspace. | no | YOUR CALL | Probably re-creatable. |
| sound-garden-night | `~/kamal/sound-garden-night` | 1.07 | Dec 9 | Overnight sound-garden outputs. | no | KEEP | Generated audio. |
| sound-out-refresh | `~/kamal/sound-out-refresh` | 1.05 | Dec 15 | Sound Out one-voice audio refresh (bulk, pad, round5). | no | KEEP | Generated audio. |
| sound-garden-images out + other | `~/kamal/sound-garden-images/out (+2 more)` | 0.23 | Dec 9 | Generated pictures. | no | KEEP | Generated pictures. |
| sound-garden-r4 other (p6, p6us, p6uk) | `~/kamal/sound-garden-r4/p6 (+2 more)` | 0.12 | Dec 9 | Small audio folders. | no | KEEP | Generated audio. |
| coach other | `~/kamal/coach/work_v6 (+1 more)` | 0.04 | Nov 26 | Small files. | no | KEEP | Small. |
| sound-garden-judge | `~/kamal/sound-garden-judge` | 0.03 | Dec 9 | Sound Garden judge tools. | no | KEEP | Small. |

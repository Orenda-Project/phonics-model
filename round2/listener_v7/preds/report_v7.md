### calibrated (M3 = per-sound + per-condition, nominal x chosen by cross-validation on validation speakers): accept of correct / wrong accepted (macro of 5 wrong types)

| model | T1c clean | T1c phone-sim | Chaski held-out (LOSO) | NNCES child test | top-1 T1c / Chaski / child |
|---|---|---|---|---|---|
| v5-tiny-3MB | 58 / 17 | 47 / 14 | 7 / 6 | 35 / 11 | 51 / 10 / 29 |
| v6-tiny-3MB | 47 / 11 | 42 / 8 | 4 / 3 | 29 / 10 | 39 / 14 / 18 |
| v7-tiny-1MB | 43 / 7 | 34 / 7 | 39 / 15 | 31 / 6 | 49 / 81 / 33 |
| v7-tiny-3MB | 45 / 8 | 37 / 8 | 38 / 15 | 36 / 7 | 51 / 88 / 35 |
| v7-tiny-5MB | 49 / 7 | 39 / 6 | 37 / 14 | 37 / 8 | 46 / 86 / 38 |
| v6-big-c5 | 74 / 7 | 58 / 9 | 56 / 14 | 43 / 9 | 67 / 95 / 38 |
| big+ver7 | 67 / 6 | 51 / 6 | 33 / 9 | 71 / 11 | 66 / 95 / 38 |

### ablation of the calibration method (accept correct / wrong accepted)

| model | method | T1c clean | T1c phone-sim | Chaski LOSO | NNCES child |
|---|---|---|---|---|---|
| v5-tiny-3MB | M0 (x*=0.1) | 59 / 16 | 50 / 15 | 9 / 7 | 35 / 12 |
| v5-tiny-3MB | M1 (x*=0.08) | 55 / 15 | 49 / 14 | 7 / 6 | 31 / 10 |
| v5-tiny-3MB | M2 (x*=0.1) | 59 / 16 | 50 / 14 | 10 / 8 | 36 / 12 |
| v5-tiny-3MB | M3 (x*=0.08) | 58 / 17 | 47 / 14 | 7 / 6 | 35 / 11 |
| v6-tiny-3MB | M0 (x*=0.1) | 46 / 9 | 39 / 7 | 1 / 2 | 26 / 7 |
| v6-tiny-3MB | M1 (x*=0.1) | 54 / 12 | 45 / 10 | 4 / 3 | 34 / 10 |
| v6-tiny-3MB | M2 (x*=0.1) | 54 / 11 | 43 / 9 | 5 / 3 | 36 / 11 |
| v6-tiny-3MB | M3 (x*=0.08) | 47 / 11 | 42 / 8 | 4 / 3 | 29 / 10 |
| v7-tiny-1MB | M0 (x*=0.1) | 28 / 5 | 26 / 5 | 29 / 9 | 22 / 4 |
| v7-tiny-1MB | M1 (x*=0.1) | 30 / 6 | 29 / 6 | 47 / 16 | 29 / 6 |
| v7-tiny-1MB | M2 (x*=0.12) | 38 / 7 | 33 / 7 | 57 / 21 | 35 / 9 |
| v7-tiny-1MB | M3 (x*=0.08) | 43 / 7 | 34 / 7 | 39 / 15 | 31 / 6 |
| v7-tiny-3MB | M0 (x*=0.1) | 33 / 5 | 29 / 6 | 43 / 16 | 25 / 4 |
| v7-tiny-3MB | M1 (x*=0.12) | 45 / 8 | 33 / 8 | 59 / 22 | 39 / 9 |
| v7-tiny-3MB | M2 (x*=0.1) | 38 / 7 | 30 / 6 | 47 / 18 | 30 / 6 |
| v7-tiny-3MB | M3 (x*=0.08) | 45 / 8 | 37 / 8 | 38 / 15 | 36 / 7 |
| v7-tiny-5MB | M0 (x*=0.1) | 30 / 5 | 30 / 5 | 31 / 12 | 24 / 4 |
| v7-tiny-5MB | M1 (x*=0.1) | 42 / 7 | 33 / 7 | 48 / 17 | 32 / 7 |
| v7-tiny-5MB | M2 (x*=0.1) | 37 / 7 | 33 / 7 | 56 / 20 | 35 / 7 |
| v7-tiny-5MB | M3 (x*=0.08) | 49 / 7 | 39 / 6 | 37 / 14 | 37 / 8 |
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
| v6-tiny-3MB | T1c_clean | 51 | 43 | 5 | 13 | 34 | 53 |
| v6-tiny-3MB | T1c_phone_sim | 46 | 47 | 7 | 10 | 42 | 49 |
| v6-tiny-3MB | nn_children_test | 38 | 59 | 3 | 13 | 58 | 29 |
| v7-tiny-1MB | T1c_clean | 42 | 46 | 12 | 7 | 22 | 71 |
| v7-tiny-1MB | T1c_phone_sim | 36 | 54 | 11 | 7 | 25 | 68 |
| v7-tiny-1MB | nn_children_test | 32 | 65 | 3 | 6 | 48 | 46 |
| v7-tiny-3MB | T1c_clean | 46 | 45 | 9 | 8 | 19 | 73 |
| v7-tiny-3MB | T1c_phone_sim | 37 | 51 | 12 | 7 | 22 | 71 |
| v7-tiny-3MB | nn_children_test | 35 | 61 | 4 | 7 | 42 | 50 |
| v7-tiny-5MB | T1c_clean | 50 | 41 | 9 | 8 | 19 | 73 |
| v7-tiny-5MB | T1c_phone_sim | 38 | 54 | 8 | 6 | 21 | 73 |
| v7-tiny-5MB | nn_children_test | 36 | 60 | 4 | 8 | 41 | 51 |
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
| v6-tiny-3MB | T1c_clean | 39 | 55 | 5 | 7 | 40 | 53 |
| v6-tiny-3MB | T1c_phone_sim | 36 | 58 | 7 | 5 | 46 | 49 |
| v6-tiny-3MB | nn_children_test | 18 | 79 | 3 | 5 | 66 | 29 |
| v7-tiny-1MB | T1c_clean | 25 | 63 | 12 | 4 | 25 | 71 |
| v7-tiny-1MB | T1c_phone_sim | 25 | 64 | 11 | 3 | 29 | 68 |
| v7-tiny-1MB | nn_children_test | 18 | 79 | 3 | 3 | 52 | 46 |
| v7-tiny-3MB | T1c_clean | 30 | 61 | 9 | 4 | 23 | 73 |
| v7-tiny-3MB | T1c_phone_sim | 26 | 62 | 12 | 3 | 25 | 71 |
| v7-tiny-3MB | nn_children_test | 20 | 76 | 4 | 3 | 47 | 50 |
| v7-tiny-5MB | T1c_clean | 24 | 67 | 9 | 4 | 23 | 73 |
| v7-tiny-5MB | T1c_phone_sim | 29 | 63 | 8 | 4 | 23 | 73 |
| v7-tiny-5MB | nn_children_test | 19 | 77 | 4 | 3 | 46 | 51 |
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
| v6-tiny-3MB | 74 | 48 | 34 | 4 | 1 | 9 | 0.90 | 78 / 48 / 11 |
| v7-tiny-1MB | 52 | 38 | 6 | 4 | 8 | 29 | 0.80 | 44 / 25 / 0 |
| v7-tiny-3MB | 59 | 47 | 9 | 4 | 10 | 37 | 0.82 | 48 / 33 / 3 |
| v7-tiny-5MB | 48 | 36 | 14 | 4 | 12 | 29 | 0.84 | 41 / 24 / 3 |
| v6-big-c5 | 56 | 23 | 0 | 19 | 25 | 63 | 0.90 | 74 / 27 / 0 |
| big+ver7 | 59 | 28 | 3 | 7 | 38 | 69 | 0.93 | 78 / 25 / 0 |

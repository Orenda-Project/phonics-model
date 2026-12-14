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

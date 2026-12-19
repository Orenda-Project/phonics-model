# Gate 3 phone clean check, td5a vs X1 (2026-12-19)
Own S25 thresholds (fit on the p7 pool, x=0.10, as shipped), variant 0 scoring, accept % on CORRECT clips of the phone-ised clean sets.

| set | n | X1 | td5a | td5a minus X1 |
|---|---|---|---|---|
| t2_ph (T1c + chk_vc) | 84 | 51.2 | 36.9 | -14.3 FAIL |
| t2_ph, T1c part | 42 | 50.0 | 52.4 | +2.4 |
| t2_ph, chk_vc part (7 speakers) | 42 | 52.4 | 21.4 | -31.0 FAIL (paired: X1 only 14, td5a only 1) |
| cal_ph (6 speakers) | 826 | 36.4 | 33.9 | -2.5 |
| both pooled | 910 | 37.8 | 34.2 | -3.6 (pooled number hides the t2_ph failure) |

Wrong-accept on the same phone-ised rows (both pooled): AV 11.3 -> 2.1, SCHWA 12.0 -> 3.2, NEAR 2.7 -> 3.3, RAND 2.2 -> 3.3, ART 21.8 -> 22.2.

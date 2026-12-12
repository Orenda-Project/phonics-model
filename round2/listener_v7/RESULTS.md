# Listener v7 results (INTERIM, 2026-12-12 afternoon)

**Status: the tiny students are NOT finished.** The training box (spark) hard-rebooted twice while A/B/C were training and then went offline (about 13:10 PKT, still offline when this was written).
Checkpoints at step 2500 of 8000 are on spark only. This file reports everything that did finish (big model, calibration, children data, ear agreement). The tiny tables are marked TODO and will be filled when the box returns.
Every number is a machine score. Nobody has listened to any of it.

## Short answer so far

| job | result |
|---|---|
| 1 Tiny student from c5 (>= 8000 steps, phone-mic augmentation, 1/3/5 MB) | NOT DONE (needs the box). Does it beat v5 tiny 3 MB? Unknown. The step-2000 test checkpoint (not final) had T1c top-1 36, accept@10 21 for 3 MB: worse than v5 tiny, as expected this early at high learning rate. |
| 2 Threshold calibration on phone-quality audio | DONE for v5/v6 tiny and the big model. Main finding: the old "thresholds too strict" story is only partly true. Even with a threshold picked on the Chaski test clips themselves (an upper bound, not deployable), the big model accepts 44% of correct Chaski clips at 10% wrong accepted, because most of its "wrong" load there is the consonant-plus-vowel kind. Without that kind, wrong accepted is about 0% for near-miss and random sounds and about 10% for artefacts, at 56-65% accepted. |
| 3 Children (NNCES) | DONE as data. 50 children, 42 of the 47 sounds, 43,512 phone cuts (35 children train / 5 val / 10 test). A new verifier trained with those cuts lifts accepted correct on held-out child phone cuts from 43% to 71% (wrong accepted 9% to 11%). These are phones cut from words, not isolated sounds. |
| 4 Agreement with the owner's ear | DONE for big model and v5/v6 tiny (table below). v7 tiny TODO. |

Target (80% of correct accepted, at most 10% wrong accepted, letter names rejected at least 85%): **not met by any model**, same as v6.

## Children data (job 3)

- NNCES (Kaggle copy, CC0-1.0 in the dataset metadata, 50 Telugu-L1 children aged 8-12, 10,000 wav at 44.1 kHz stereo): the download has **no transcripts** (the description says there are word-level ones; they are not in the copy). Spontaneous speech (5,000 clips) is not used: no transcript and accented child speech.
- Read speech (5,000 clips): every child reads the same 9 sentences plus a counting task, 10 times. The prompt of each clip is recovered by matching a free phone decode (HuBERT phoneme-en CTC, the aligner family used for the so762 cut) against the 9 prompts (normalised phone edit distance <= 0.6 and a 0.08 margin to the second-best prompt). 3,098 of 5,000 clips matched. (ASR was tried first and dropped: too slow on the shared GPU.)
- The canonical phones of the matched prompt are force-aligned to the clip (CTC Viterbi). A phone is kept only if the recogniser's own greedy decode agrees (edit flag 0) and its probability margin is at least -0.7. 43,512 cuts kept (cap 30 per child per sound), core + 0.10 s context, same pack format as the stage-1 data (`work/nnces.*` on spark, not in git).
- Split by child, asserted in code: 35 train / 5 val / 10 test children. Sound coverage 42 of 47 (not covered: schwa-r variants and a few rare ones; see `data/nnces.stats.json`).
- Caveats: labels come from the prompt text plus the recogniser, nobody checked them by ear; accented speech means the recogniser's "heard" phone can differ from what a native listener hears; cuts come from words, not isolated sounds.
- **US pronunciation words (Kaggle)**: dataset metadata says apache-2.0, but the description says the audio was scraped from a commercial dictionary site, so the uploader's licence tag does not give rights to that audio. **Skipped.** (`data/licence_metadata/`.)

## Calibration (job 2)

Method: validation speakers only (web small voices + Hillenbrand val, clean copy and phone-degraded copy; NNCES val children; Chaski through leave-one-speaker-out), wrong clips = neighbour sound, random sound, consonant plus added vowel, artefact, letter name, all asked for the sound they claim. Four methods:
M0 v6 style (one threshold, clean validation), M1 one threshold from clean + phone-degraded + child validation, M2 per condition (clean | phone) with a clip-level detector, M3 per condition plus per sound (shrunk to the condition threshold). The nominal wrong-accept level is chosen by grouped cross-validation over validation speakers so that held-out validation speakers land at 10%.
The clip-level condition detector is weak (63% on val clean-vs-degraded), so M2 and M3 are mostly M1 with per-sound adjustments.

(Tables: see `preds/calib_*.json` and the output of `scripts/report7.py`; filled in the final version.)

## Not verified

Any listening, any real phone microphone, any real child saying an isolated sound, the NNCES labels, the tiny students (not finished), on-device speed of v7 tiny.

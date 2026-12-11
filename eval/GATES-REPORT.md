# Gates v0 report (M0.6)

Gates v0 = `eval/gates.py`, thresholds from PLAN section 8.1, all uncalibrated guesses (see the `T` dict). Reproduce: `.venv/bin/python -u eval/run_refs.py --with-asr`. Audio was read in place and never copied.

**A gate pass is not approval. Nobody listened to any clip as part of this report.** Machines may only reject. The fail counts below show what v0 trips on; they say nothing about whether a clip sounds right.

Not implemented in v0: gate 8 (vowel formant windows, needs accepted clips), gate 11 (phone recogniser: torch/transformers not installed, model id unverified), gate 12 (closeness, needs accepted takes). Gate 10 (Whisper base.en, CPU, int8) ran. Whisper gave 11 letter-name fails on Jugnu in one run and 12 in another, so gate 10 counts are not exactly repeatable; it also mistakes some noises for words. The "real word" half of gate 10 uses the system English word list, a crude stand-in.

## Jugnu (23 TTS letter sounds, no K V Z)

23 clips, 22 fail at least one gate. Fails per gate: length 11, letter name/real word 12, release short 9, voiced 7, unvoiced 4, lead silence 1, active RMS 1, h unvoiced 1, h broadband 1.

FINDINGS.md does not list wrong clips one by one, so "wrong" is our reading of it: (a) consonants spelled with a schwa tail ("buh", "kuh", "duh", "guh", "juh", "puh", "kwuh", "tuh", "wuh", "yuh"; 10 clips) or (b) clips longer than 1.5 x the ReadingCraft length in `scores.json` (11 clips: c d e f g h j n o s u). Union = 17 clips.

- Caught by at least one gate **including Whisper gate 10**: 17 of 17.
- Caught by the signal gates alone (no ASR): 16 of 17 (missed: e).
- Plan pass rule is at least half (a guess): met either way.

Caveat: v0 also fails 22 of 23 Jugnu clips, and also fails most clips from every source below, so a high catch rate here shows over-rejection as much as skill. The real test is the false-reject rate on accepted spk01 takes in M1.

## Human letter clips (24 files, 23 mapped; J and Z do not exist)

23 clips, 23 fail at least one gate. Raw values only; each clip says the sound about twice, so length (20 fail), one-segment (15) and lead silence (14) trip by construction. Others: active RMS 18, letter name 12, voiced 9, HNR 8, release 3, end-cut 2, unvoiced 1, h broadband 1. Not calibration data.

## ReadingCraft (private reference, aggregates only)

47 clips, 40 fail at least one gate. Length 31, letter name/real word 24, HNR 12, voiced 11, peak above -3 dBFS 7, release 7, active RMS 5, buzz-to-end 3, frication-in-tail 2, unvoiced 1. Teacher-grade reference material trips v0 often (note the 0.37 s p and 0.50 s short-a from the plan), so the length bands and the voicing thresholds need loosening in M1.

## Night-run takes (`phonics-studio-local/voices/{uk,us}/<sound id>/<n>.mp3`)

Mapping is clear (folder name = sound id). No verdicts exist for these takes, so there is no "known wrong" count. Gate 10 was not run on them.

| | clips | fail >= 1 gate | pass all gates that ran |
|---|---|---|---|
| uk | 1297 | 1258 | 39 (18 of 46 sounds have one) |
| us | 1330 | 1295 | 35 (21 of 46 sounds have one) |

Most common fails (uk / us): length 713 / 687, peak above -3 dBFS 583 / 641 (takes were loudness-normalised to about -18 LUFS), voiced 529 / 576, HNR 453 / 456, release 288 / 315, unvoiced 192 / 183, end-cut 179 / 170, burst missing 163 / 146. The peak gate is probably mis-set for these files (guess); it is a calibration item, not evidence the takes are bad.

## What to do next (M1)
Calibrate on accepted takes with `eval/calibrate.py`, loosen what rejects accepted clips, then re-report catch rates on Jugnu and on night-run takes that the teacher marks wrong.

# refdata: isolated-sound clips we already hold (Task A)

Written 2026-12-11. All data is `tier=research`: internal, never shipped. No audio is in this repo (`*.wav`/`*.mp3` are gitignored; only manifests and tables are here). The audio lives on spark in `~/kamal/phonics-model/refdata/clips/` and `clips_unreviewed/`. The ReadingCraft clips are copyrighted: internal use on spark only, aggregates only in any page. Speakers are labels only.

Rebuild: copy the sources to `refdata/_src/` on spark (see the top of `build_refdata.py`) and run `.venv-a/bin/python refdata/build_refdata.py`. Sources were only read. All clips are mono, 22050 Hz, 16-bit wav.

## What is in each list

| list | file | source | speaker | clips | sounds covered | mean / min / max s |
|---|---|---|---|---|---|---|
| main | `manifest.jsonl` | human teacher letter clips (`human_ak2`) | spk_t001 | 41 takes (from 24 files) | 23 of 47 | 0.55 / 0.30 / 0.94 |
| main | `manifest.jsonl` | reference course (`readingcraft`) | spk_r001 | 47 | 46 of 47 (no `aw-au`) | 0.52 / 0.26 / 0.79 |
| main | | `approved_synth` | | **0** (no approval record found, see below) | | |
| separate | `known_wrong.jsonl` | Jugnu TTS letter sounds | spk_j001 | 23 | 23 | 0.98 / 0.44 / 2.24 |
| separate | `unreviewed_synth.jsonl` | night-run synthetic takes, UK 1297 + US 1330 | model + voice label | 2627 | 46 per accent | 0.53 / 0.10 / 11.7 |

Main manifest total: 88 clips. Fields: `path` (relative to `refdata/`), `sid`, `ipa` (the UK column of `inventory/en.tsv`), `spk`, `accent`, `source`, `duration`, `tier`, `status`, plus `take`, `cut_s`, `cut_how`, `src_file` for human clips. `status` is `real` (main), `known_wrong` (Jugnu) or `unreviewed` (night takes). Per-sound counts are in `stats.tsv`.

Accent is `unknown` for human, ReadingCraft and Jugnu: research 03 gives the teacher's chosen target accent (British) but says nothing about the accent of the recorded staff voice or the course voice, so I did not guess.

## 1. Human teacher letter clips: 24 files -> 41 single takes

Source: the 44.1 kHz mp3 files (the `.wav` copies on spark are 16 kHz). Method: 10 ms RMS envelope, adaptive threshold (10th percentile floor + 35% of the way to the peak, 50 ms smoothing), gaps under 150 ms merged, blips under 60 ms dropped, 60 ms of lead and 120 ms of decay kept, 10 ms fades. I checked each cut against the envelope plot (`human_cuts.png`, cut windows in orange; `human_cuts.json` has every window) and against the take count I read by eye from the same plot.

- The earlier failure on F, P, M, U is real. The automatic cutter was fooled because F and P sit on a high noise floor (about -45 dB, so a fixed 30 dB window never closes) and M and U have a pre-sound bump. For these four I looked at the spectrogram plus the >3 kHz and <1 kHz band energy and chose times by hand: F 0.22-0.80 and 1.82-2.30 s (frication rises at 0.30 and 1.90, falls at 0.72 and 2.22); P 0.58-1.00 and 1.82-2.20 (bursts at 0.65 and 1.88); M 0.52-1.25 and 1.96-2.80 (murmur 0.60-1.15 and 2.05-2.72); U 0.12-0.62 and 1.60-2.12.
- The adaptive cutter then gave the expected count on all other 20 files.
- **The brief says each clip has the sound about twice. That is true for 17 files. A, B, E, K, L, Q and W contain only one take**, so the total is 17 x 2 + 7 = 41, not 48.
- V take 1 starts at 0.00 s: the recording begins already inside the sound.
- C and K both map to `stop-ck` (3 takes: C twice, K once). The letter-to-sound mapping (A short-a, E short-e, I short-i, O short-o, U short-u, Q extra-qu, X extra-x, ...) is the one `eval/run_refs.py` already uses. Nobody listened to the cuts; this is a numeric check only.
- No J, no Z, no digraphs, no vowel teams, no r-vowels, no schwa, no `aw-au`: 24 of 47 sounds have no human clip.

## 2. Reference course: 47 files -> 47 clips, 46 sounds

Mapping is the one in `eval/run_refs.py`. `aw-au` has no reference clip. `u-long` is mapped to `long-oo` (as `run_refs.py` does), so `long-oo` has two clips; that mapping is unverified (it may be /juː/). Durations here are 0.52 s mean, shorter than the 0.57 s in research 03: Python's mp3 decoder drops about 0.05 s of encoder padding that `ffprobe` counts (checked on `p`: 0.366 s vs 0.315 s). Not trimmed otherwise.

## 3. Synthetic takes: approval record NOT found

I searched: the local `phonics-studio-local/` (manifest, built site JS, `rc/`), `jugnu-baseline/`, `tts-spellings/`, and on spark `sound-garden-night`, `sound-garden-r2`, `-r3`, `-r4`, `-factory`, `-fix2`, `-fix3`, `-pending`, `-judge`, plus a content search for `approved` / `verdict` across `~/kamal` (read-only, venvs and model folders skipped). Findings:

- The studio manifest says in its own note that the takes are ranked by an automatic score and that this "is NOT a verdict".
- The studio's Voice Check page stores the teacher's Right/Wrong marks only in the browser (`localStorage`, keys `sg_voice_picks_v2` and a verdict map). Nothing on disk holds those marks. This agrees with research 03: the review-3 verdict file is lost, and which 34 of 46 UK sounds were approved is unknown.
- Every `verdict` file I found on spark is a machine gate result (Whisper / wav2vec2 / bar comparison), not the teacher's. `sound-garden-factory/my_review.jsonl` rates example sentences, not sound takes.
- So **`approved_synth` is empty.** All 2627 night takes go to `unreviewed_synth.jsonl` and must not be treated as correct. Mapping `n` -> model/voice/text comes from the studio `voices/manifest.json`; the spark `night/final/` folder holds only 2116 of the 2627 (the rest exist only in the studio folder), so the studio mp3s were used. Speaker label = `<model>:<voice>` (for example `kokoro:bf_isabella`).
- To recover the verdicts: the teacher's browser profile on the machine that ran Phonics Studio may still hold `localStorage`, or ask the teacher to repeat review 3 on the 12 unknown sounds.

## 4. Jugnu negatives

23 clips (no K, V, Z; letters only). Labelled `known_wrong` following research 03 and `GATES-REPORT.md`: by our reading 17 of 23 are wrong (schwa tails or too long); the other 6 might be passable, so "known wrong" is a strong label for the set, not for every single clip.

## Limits

Two real speakers only (one teacher recording, one course voice), accent unknown, both mp3-sourced (lossy). 23 of 47 sounds have a human clip. 1 clip per sound for the course voice. Cuts were checked by numbers and plots, not by ear.

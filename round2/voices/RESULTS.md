# Voice multiplier: results (round 2, written 2026-12-12)

All clips are tier=research. Nobody has listened to any converted clip, including me. The numbers below come from signal checks and a phoneme-recogniser distance, not from ears. Clips made from the reference course (386 of the kept ones) are internal only and marked `restricted=readingcraft`. No audio or weights are in git; audio stays on spark in `~/kamal/phonics-model/round2/voices/` (2.9 GB).

## What was done

Every real source clip (315: 41 human-teacher takes, 47 reference-course clips, 227 website clips; all 47 sounds) was converted into every target voice (15). That is 4725 clips made. 2452 pass the quality filter (52 percent), 2273 were rejected with reasons (`rejects.jsonl`).

## Target voices (15)

References are clean, steady speech of 11 to 15 s made by Kokoro or Piper (free), plus the owner's own reference clip as v01. The owner's earlier trial that used short noisy open-corpus clips was judged worse, so none are used. The two child-friendly voices are a Kokoro voice with pitch and formants raised by Praat; they are synthetic and not children. Spread was checked with speaker x-vectors (WavLM) plus median pitch; one near-duplicate (British woman, pitch within 8 percent and x-vector distance under 0.05) was dropped.

| voice | description | pitch (Hz) | nearest other voice (x-vector distance) |
|---|---|---|---|
| v01 | British woman, bright (the owner's reference voice) | 218 | v02 (0.05) |
| v02 | British woman, mid | 183 | v01 (0.05) |
| v03 | British woman, clear and light | 186 | v01 (0.11) |
| v04 | American woman, mid | 196 | v05 (0.11) |
| v05 | American woman, clear | 179 | v04 (0.11) |
| v06 | American woman, low | 150 | v05 (0.12) |
| v07 | American woman, low and warm | 155 | v03 (0.14) |
| v08 | British man, mid | 142 | v09 (0.19) |
| v09 | British man, northern accent, low | 103 | v10 (0.09) |
| v10 | British man, low, older-sounding (by pitch only) | 119 | v09 (0.09) |
| v11 | American man, low, mature | 112 | v08 (0.20) |
| v12 | American man, mid | 131 | v13 (0.09) |
| v13 | American man, mid-high | 155 | v12 (0.09) |
| v14 | child-friendly higher woman, gentle (pitch-raised) | 264 | v15 (0.10) |
| v15 | child-friendly very high voice, small and bright (pitch-raised) | 296 | v14 (0.10) |

How different: 5 men and 8 women spread from about 100 to 300 Hz, 7 British-leaning and 8 American-leaning. The x-vector distances are small in absolute terms (all synthetic voices look alike to this model), v01 and v02 are the closest pair (0.05) and I kept both because their pitch differs by 19 percent. "Older" is a pitch guess: no voice is verified as old. Voice files: `refs/` on spark, details in `voices.json`.

## Method per sound class

Settings are the owner's exactly: Seed-VC 30 diffusion steps, auto F0 adjust, seed 1, 0.15 s silence pad on each side. Post-processing: resample to 22050 Hz, align to the source, never start before 0.13 s (cuts the Seed-VC start click without touching stop bursts, which start at 0.15 s or later), crop to the source length, short fades, peak 0.9, 16-bit mono.

A pilot compared five methods on 88 teacher and course sources, voices v01 and v14, with the same filter. Pass rates (share of clips passing the filter):

| class | Seed-VC | Seed-VC f0 | kNN-VC | OpenVoice v2 | CosyVoice3 VC (v01 only, partial) |
|---|---|---|---|---|---|
| stops (and qu, x) | 0.44 | 0.42 | 0.36 | 0.39 | 0.57 (n=21) |
| unvoiced fricatives (s sh f th h) | 0.73 | 0.73 | 0.39 | 0.73 | 0.38 (n=8) |
| voiced fricatives (v z zh voiced th) | 0.00 | 0.25 | 0.22 | 0.33 | n=2 |
| nasals, l, r, w, y | 0.44 | 0.53 | 0.63 | 0.65 | 0.79 (n=14) |
| vowels | 0.50 | 0.62 | 0.47 | 0.55 | 0.61 (n=23) |

Chosen (and why):
- **Stops, unvoiced fricatives, vowels: plain Seed-VC.** Best or near-best content closeness (median content ratio 0.28 to 0.63) and the strongest real voice change. For unvoiced fricatives this follows the measured rule from the earlier review. Seed-VC f0 would give vowels +0.12 in pass rate, but it is about 5 times slower on this shared GPU; I did not rerun vowels with it.
- **Voiced fricatives: Seed-VC f0** (the review's rule: plain kills the buzz). Still the weakest class.
- **Nasals, l, r, w, y: OpenVoice v2.** Highest pass rate among the methods that are cheap enough to run on everything (kNN-VC and OpenVoice take seconds per clip).
- **Not used:** Chatterbox VC (never for s; not piloted), kNN-VC (loses content most: median ratio 0.72), CosyVoice3 VC (nicest pass rate for stops, sonorants and vowels but about 7 s per clip with rtf 7 on the shared GPU, so it could not cover 4725 clips; the pilot was stopped at 67 of 88 clips and only for v01). Using CosyVoice for stops, sonorants and vowels is the obvious next step if time allows.

## Quality filter (every clip against its own source)

A clip is rejected if any of these hold: voiced fraction, centre of gravity, high-band share, loud-part length or burst changed beyond the review's limits (flags such as `lost_voicing`, `gained_hiss`, `cog_shift`, `lost_hiss`, `stop_longer`, `shorter`, `longer`); envelope correlation with the source under 0.6; phoneme-posterior DTW distance to the own source more than 0.85 times the distance to other sounds (`content_drift`); for voiced sounds, harmonics-to-noise under 6 dB or more than 8 dB below the source (`noisy`); for voiced sources, the clip's speaker embedding is closer to the source than to the target by more than 0.05 (`speaker_not_changed`). The speaker check is applied only to voiced sources because x-vectors on hiss and bursts were uninformative in the pilot (median change about 0). Thresholds are in `scripts/decide_lib.py`; the measures for each clip are in `manifest.jsonl` (`quality`, `drift`).

Totals: made 4725, kept 2452, rejected 2273. Rejection reasons (a clip can have several): speaker_not_changed 1105, content_drift 678, noisy 618, cog_shift 166, shorter 140, longer 88, stop_longer 85, gained_hiss 27, lost_hiss 20, lost_voicing 12, others under 10.

Per voice (made 315 each):

| voice | kept | kept share | sounds covered of 47 | noisy | speaker not changed |
|---|---|---|---|---|---|
| v01 | 180 | 0.57 | 46 | 28 | 69 |
| v02 | 183 | 0.58 | 47 | 37 | 57 |
| v03 | 189 | 0.60 | 47 | 8 | 59 |
| v04 | 178 | 0.57 | 46 | 31 | 79 |
| v05 | 169 | 0.54 | 47 | 24 | 82 |
| v06 | 177 | 0.56 | 46 | 17 | 80 |
| v07 | 180 | 0.57 | 47 | 10 | 66 |
| v08 | 192 | 0.61 | 47 | 20 | 47 |
| v09 | 143 | 0.45 | 44 | 90 | 67 |
| v10 | 122 | 0.39 | 46 | 66 | 67 |
| v11 | 132 | 0.42 | 39 | 111 | 76 |
| v12 | 163 | 0.52 | 47 | 78 | 59 |
| v13 | 174 | 0.55 | 46 | 29 | 80 |
| v14 (child-friendly) | 127 | 0.40 | 44 | 47 | 122 |
| v15 (child-friendly) | 143 | 0.45 | 47 | 22 | 95 |

Child-friendly voices: **60 percent of v14 and 55 percent of v15 were rejected** (188 and 172 of 315). For v14 the main reason is speaker_not_changed (122); content drift is also high for v15 (70). The low male voices lose even more to noise (v11: 111 noisy), partly because their reference voices have low harmonics-to-noise themselves (7 to 10 dB against 13 to 19 for the women).

Missing sounds per voice: v01, v04, v06 lack r-air; v09 lacks zh, long e, schwa; v10 lacks j; v11 lacks 8 sounds (aw-au, zh, long a, long o, ow-ou, r-or, schwa, short o); v13 lacks long a; v14 lacks aw-au, v, short u. Others cover all 47.

Per class (made, kept): vowels 1860, 978 (0.53); stops 1065, 524 (0.49); unvoiced fricatives 555, 374 (0.67); nasals, l, r, w, y 840, 445 (0.53); voiced fricatives 405, 131 (0.32).

Sounds that lose most: voiced th 19 of 90 kept, v 32 of 135, zh 20 of 75, p 30 of 105, k 35 of 120, schwa 31 of 90, short a 52 of 135, d 53 of 135, g 56 of 135, w 46 of 105, short e 60 of 135. Best: x 76 of 90, r-ure 38 of 45, sh 73 of 90, oi 35 of 45, long i 34 of 45, s 101 of 135. Noisiest (most `noisy` rejects): d 45, schwa 40, short u 38, short a 37, zh 33, b 31, short o 30, long e 30. Voiced fricatives and plosives suffer most; hiss sounds (s, sh, x) are the most robust, as the earlier review found.

Test split: 863 of the kept clips are derived from sources that are held out in `round2/listener/splits.json` (the 3 held-out website speakers and the teacher takes of d, f, m, short i, k), marked `split=test`; the other 1589 are `split=train`. Both are in the manifest with `split_role` so they can be filtered. Do not train on `split=test` rows.

## Files

- `manifest.jsonl` (same fields as `round2/data/manifest.jsonl`, plus `split`, `split_role`, `voice_group`, `src_accent`, `quality`; `accent` is the target voice's accent; paths are relative to this folder), `rejects.jsonl` (same rows with `reject_reasons`), `stats.json`, `voices.json`, `scripts/`.
- On spark: `clips/<voice>/` (kept audio, 22050 Hz), `raw/` and `out/` (all raw and processed conversions, kept for re-filtering), `refs/`, `work/qf/` (per-clip measurements).
- Listening page: `listen/index.html` (local, gitignored): 10 sounds (s, f, v, z, sh, m, p, t, short a, long e), one row each, Play buttons for the real clip and each voice with a kept clip for that source, plain labels, 44 px buttons, visible focus, level-matched copies. Only website or human-teacher sources are on it, never reference-course audio. Some voices are missing from a row where that source's conversion was rejected.

## Honest limits

- These clips add **voice** variety, not **pronunciation** variety: timing and articulation come from the real source clip, and the earlier review showed this gave no clear gain to the critic. The 315 sources come from few real speakers.
- Nobody has listened to the output. The filter is only as good as its measures: wav2vec2 content distance, harmonics-to-noise and x-vectors are all weak on 0.2 to 1 s clips, and the speaker check is switched off for hiss and bursts. Some passing clips may be wrong and some rejected clips may be fine.
- Child-friendly voices are adult synthetic voices with pitch and formants raised, not children, and about half of their clips are lost.
- The "older" voice is chosen by pitch only. All voices except v01 are synthetic (Kokoro or Piper); Kokoro and Piper voice licences were not re-checked here.
- v01 uses the owner's 11 s clip as the only reference; other voices use 10 to 15 s references for Seed-VC and a 32 s version for OpenVoice. The voices' ids appear in `voices.json` (`cand`).
- A shared, busy GPU made CosyVoice impractical; the CosyVoice and kNN-VC rows in the pilot table come from one or two voices only.
- Everything derived from the reference course stays internal; do not share those clips or the manifest rows with `restricted=readingcraft`.

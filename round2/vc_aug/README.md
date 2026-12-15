# vc_aug: more voices from our best sounds (2026-12-15)

Idea: take the ear-approved isolated sound clips, run them through speech-to-speech models into six clean-licence adult voices, and let the ear pick which takes may join the speaker (later listener) training data. **Everything here is machine-filtered only until Kamal's ear review.** Audio is not in git. Audio lives on spark in `~/kamal/phonics-model/round2/vc_aug/` (`out/` raw, `final/` trimmed and -18 LUFS, `src/`, `voices/`).

## Sources (64)
- 40 Sound Out clips (`ph:<id>:pure`, River voice, ear-approved). Excluded: ao, aa-r, f (no ear-correct take). p and v are included (old voice). Mapping of the 47 speaker ids to the 43 Sound Out ids: `mapping.tsv`.
- 24 public human reference clips from the speaker listening page (`page_r9b/ref`), only for the 18 weak sounds and the 8 speaker sounds with no approved Sound Out clip. Licence NOT verified (web clips): flag `web_unverified_licence`, tier C, held back by `apply_review.py` unless `--allow web_unverified_licence`.
- 8 of the 47 speaker ids have no approved Sound Out source: f, zh, aw-au, r-ar, r-or, r-ear, schwa, r-ure (only a web reference exists for them). `ng-k` has a source but no speaker id.
- Licence flags carried to every take: `gpl_kaggle` (ay ow oy uh, ng-k), `cc_by_sa_commons` (th dh iy er z ng), `cc_by_chaski` (ch j), `elevenlabs_tts_origin` (old kept TTS clips: ey aw er eh-r p kw sh v z ng ng-k iy), `teacher_derived_converted` (the approved clips are teacher recordings already converted to River; no raw teacher audio and no ReadingCraft audio is used), `river_voice_open_terms`, `web_unverified_licence`, plus `vctk_cc_by_4_target_voice` on the target side (VCTK needs attribution).

Caveat: the origin of the approved `th` clip is stated differently in two places (brief: Wikimedia Commons CC BY-SA; sound-out RESULTS.md table: Kaggle GPL for the old th take); it carries `cc_by_sa_commons` only, check before relying on it.

## Target voices (VCTK 0.92, CC BY 4.0, 15-18 s reference each, mic1, picked for clean noise floor)
v1 p225 F English Southern England; v2 p236 F English Manchester; v3 p266 F Irish; v4 p226 M English Surrey; v5 p243 M English London; v6 p263 M Scottish Aberdeen. River and Alice are not used as targets.

## Recipe (round 5, per class)
Seed-VC plain (stops, unvoiced fricatives, h, vowels), Seed-VC with f0 (v z zh dh), OpenVoice v2 (m n ng l r w y); 30 steps, seed 1, 0.15 s pad trimmed after. Weak unvoiced sounds (f s sh th h p k) also got kNN-VC and a pitch+formant shift (Praat) and `eqmatch` = no conversion (high-shelf EQ only; the same audio for every voice, a control, voice identity not changed). Per take `voice_conversion` in the manifest says which.

## Machine pre-filter (`check_clips.py`, NOT truth)
duration band (stops 0.25-0.5 s, h 0.35-0.6, continuants and vowels 0.5-0.9; if the approved source itself is outside the band, within 15% of the source), no clipping, harmonics-to-noise drop under 5 dB (voiced), voicing fraction (unvoiced: at most 0.15 or source+0.05; voiced: not devoiced), v6 verifier p(correct) >= 0.38 (re-calibrated on the r9b ear review) or, when the approved source itself scores below 0.38, not more than 0.1 below the source. Results: `summary.json`, per take in `manifest_summary.tsv` / `manifest.jsonl`.

## Files
`manifest.jsonl` (one row per take: sound ids in both systems, source, target voice, model, checks, licence flags, tier A/B/C), `apply_review.py`, `review_template.html` + `build_review.py` (page), `ids.py`, `build_sources.py` (laptop), `make_voices.py`, `build_jobs.py`, `run_convert.py`, `run_all.sh`, `check_clips.py`, `summarize.py`, `make_mapping.py`.

## Resume
```
ssh spark; cd ~/kamal/phonics-model/round2/vc_aug
./run_all.sh                         # converts missing jobs only (one job at a time, nice 10); skips existing files
export PATH=$HOME/kamal/bin:$PATH
nice -n 10 ~/kamal/vc-zoo/zenv/bin/python check_clips.py     # new clips only; rebuilds manifest.jsonl
~/kamal/sound-garden-voice/venv/bin/python summarize.py
~/kamal/sound-garden-voice/venv/bin/python build_review.py review/index.html 186
# after Kamal pastes the review text into review.txt:
python3 apply_review.py review.txt            # -> approved.jsonl (add --allow web_unverified_licence only after the licence is cleared)
```
Rule from earlier rounds: stop a model/sound combination after two rounds with no ear-correct take. This was round 1.

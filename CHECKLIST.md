# Checklist (resume from here)

Rule: tick a box only when its check has run. Add the date and where the proof is. Details for
every item are in PLAN.md section 9. Local repo: `~/Documents/free_work/phonics-model`.
Spark folder: `~/kamal/phonics-model` (`ssh spark`, check load first, no sudo).

## Done

- [x] Research: data, models, evaluation (`research/01..03`) 2026-12-11
- [x] PLAN.md written, critic round 1 fixed (52 findings) 2026-12-11. Round 2 not run.
- [x] Video-harvest route reviewed (`research/04`, PLAN 4.7). Not through a critic.
- [x] Private repo pushed: Orenda-Project/phonics-model 2026-12-11

## M0. Set up (in progress, started 2026-12-11)

- [ ] 0.1 Repo layout, `inventory/en.tsv`, `symbols.tsv`
- [ ] 0.2 Spark: folder, venv, tools, `ENV.md`
- [ ] 0.3 Piper installed at a pinned commit, base checkpoint downloaded, `phonemes.json`
- [ ] 0.3b Quick probe: what does untuned Piper say for a single phoneme? (clips on spark, nobody has listened)
- [ ] 0.4 Licence table filled (PLAN section 11) + 15-minute Kaggle search
- [ ] 0.5 Human letter clips cut into single takes (waits on consent, item K2)
- [ ] 0.6 `eval/gates.py` v0 + `eval/GATES-REPORT.md` on Jugnu and night-run takes
- [ ] 0.7 Recording page (`tools/record/`) and blind review page (`eval/review/`)

## Waiting on Kamal

- [ ] K1 Go or no-go: download third-party phonics videos to spark (internal research only)
- [ ] K2 Consent of the human-clip speaker for training and calibration use
- [ ] K3 Which Taleemabad channels and Drive folders we own outright
- [ ] K4 Book the teacher: sitting 1 about 40 min, sitting 2 about 75 min; consent form signed
- [ ] K5 GPL question for the Piper route (or accept "only our own model ships")
- [ ] K6 Will the dataset and repo be public later?
- [ ] K7 The 12 unapproved UK sounds from review 3, if remembered (file lost)

## Next (not started)

- [ ] M1 Record the teacher, ship Plan 0 clips, calibrate gates (needs K4)
- [ ] Harvest pilot: 3 channels, 1 day (needs K1; own videos need K3)
- [ ] M2 / E0 The decisive experiment: Piper fine-tune vs own small model vs voice conversion
- [ ] M3 onward: see PLAN.md

## Log

- 2026-12-11: M0 started. Three builders: spark + Piper, repo + gates, licences.

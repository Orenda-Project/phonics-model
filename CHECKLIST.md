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

- [x] 0.1 Repo layout, `inventory/en.tsv` (47 sounds), `symbols.tsv` 2026-12-11, `inventory/check.py` passes
- [x] 0.2 Spark: `~/kamal/phonics-model`, `.venv-a` (torch CUDA works), `ENV.md` 2026-12-11. Not installed: Montreal Forced Aligner (needs conda), wav2vec2 espeak model
- [x] 0.3 Piper at commit eb3006d built in `.venv-piper` (no sudo), base checkpoint + alba medium voice downloaded 2026-12-11
- [x] 0.3b Probe run 2026-12-11: `experiments/probe-piper-untuned/REPORT.md`. Piper accepts one phoneme; 141 clips made. NOBODY HAS LISTENED. Listen page: `experiments/probe-piper-untuned/index.html` (local only, audio not in git)
- [ ] 0.3c Kamal and the teacher listen to the probe page
- [x] 0.3d Piper trains on one-token items mechanically: YES 2026-12-11 (`experiments/e0-mech/REPORT.md`; 30 steps, stand-in synthetic audio, says nothing about quality). 4.4 GB left on spark in `e0-mech/` (safe to delete `run/`)
- [x] 0.4 Licences read: `research/05-licences.md` 2026-12-11. Open: LibriTTS-R conflict (do not download), Piper/GPL question (K5), Kaggle needs a manual look, PLAN section 11 not yet updated from 05
- [ ] 0.5 Human letter clips cut into single takes (waits on consent, item K2)
- [x] 0.6 `eval/gates.py` v0 + `eval/GATES-REPORT.md` 2026-12-11. Selftest passes. Catches 17 of 17 known-wrong Jugnu clips but over-rejects (fails 85%+ of every source); peak gate threshold wrong for -18 LUFS clips. Gates 8, 11, 12 wait for accepted takes (M1)
- [ ] 0.7 Recording page (`tools/record/`) and blind review page (`eval/review/`)

## Waiting on Kamal

- [x] K1 GO from Kamal 2026-12-11: harvest phonics videos to spark, research tier, internal only. He also said: use everything we have (human Drive clips, ReadingCraft, spark) to train; these stay research tier until K2 and licences are settled
- [ ] K2 Consent of the human-clip speaker for training and calibration use
- [ ] K3 Which Taleemabad channels and Drive folders we own outright
- [ ] K4 Book the teacher: sitting 1 about 40 min, sitting 2 about 75 min; consent form signed
- [ ] K5 GPL question for the Piper route (or accept "only our own model ships")
- [ ] K6 Will the dataset and repo be public later?
- [ ] K7 The 12 unapproved UK sounds from review 3, if remembered (file lost)

## Gauntlet run (started 2026-12-11, Kamal: "do not stop, train it properly")

Bar: the human teacher clips and the private reference-course clips. Measurable half: a sound-ID
classifier trained on real clips must recognise the model's sounds as often as held-out real ones.
Final gate is always Kamal and the teacher listening. Each round: build, machine critic, listen page.

- [x] G1 Harvests run 2026-12-11. YouTube (`harvest/stats.md`): WEAK, 78 clips, 3 UK speakers, 28 sounds have none, about 28% labels doubtful, YouTube blocked 35 sources. Websites (`webharvest/REPORT.md`): 227 clips, 7 sources, all 47 sounds, unvetted. Nobody has listened to either
- [x] G1c Kamal listened to the website sample (92 clips) 2026-12-11: "these are perfect". His ear only, the teacher has not checked. Website clips are approved as round 1 training data
- [x] G1b Voice-conversion review 2026-12-11 (`vcreview/REPORT.md`). Rules: plain Seed-VC for s sh f th h; Seed-VC f0 for v z zh (plain turns v into f); never Chatterbox for s; cut the 0.13 s start click; stops get longer. Converted voices fall into about 3 groups, no collapse. Judge test: small gain, not significant (0.250 to 0.319 top-1). Listen page: `vcreview/sample/index.html`
- [x] G2 Existing clips manifest 2026-12-11 (`refdata/REPORT.md`): 88 real clips (41 human takes, 47 reference course), 23 known-wrong, 2627 unreviewed model takes. Teacher approval marks NOT found (they lived in browser localStorage)
- [ ] G3 Critic v1 built 2026-12-11 (`critic/REPORT.md`), smoke test only: 2 speakers, real clips 23-41% top-1, untuned Piper 5-9%. Too weak to judge. RETRAIN on harvest data (command in critic/REPORT.md) before trusting it
- [x] G4 Round 1 trained 2026-12-11 (`round1/REPORT.md`): Piper fine-tune on 244 clips (3.0 min) converted to the Alice voice with Kamal's Seed-VC setup (f0 variant for v z zh th-voiced). Best by judge: run A step 5500. Model 63.5 MB. 18 GB on spark in `round1/`
- [ ] G5 Judge v2: round 1 34% top-1 / 66% top-3, untuned 2% / 13%, real 43% / 74% (47 clips each, about 7 points error; judge itself only 31% on a held-out voice). Worst: v, th-voiced, short oo, t, d, p, short e, z, long oo, schwa. Stops too long (0.8 s vs 0.4-0.5). Ordinary words no longer work. WAITING: Kamal listens to `round1/listen/index.html`
- [ ] G6 Next rounds: fix the biggest gap, retrain, re-judge (log each round below)

## Overnight run (Kamal 2026-12-11: "do not ask me anything till morning", both models tiny, private HF repo)

Hugging Face: private model repo `oyekamal/phonics-models` (created; research tier, never public).
Folders on spark: `~/kamal/phonics-model/round2/{data,listener,speaker_tiny,speaker_piper}`.

- [x] N1 DONE 2026-12-12 (`round2/data/STATS.md`): 1403 rows (315 real, 1088 converted in 5 voices, 7 methods), 358 negatives, 19% of converted flagged for drift. 8 sounds have only 3 real clips. Test split: `round2/listener/splits.json`
- [x] N2 Listener v3 DONE (`round2/listener/RESULTS.md`): WEAK. Unseen website speakers: 35% top-1, 53% top-3. Verification: accepts about 55-61% of correct clips at about 10% wrong accepted. Converted data did not help on unseen real speakers. Confuses m/n, d/g, k/t. Tiny version: 0.9 MB ONNX, same top-1, weaker verification
- [x] N2b Listener v4 2026-12-12 (`round2/listener_v4/RESULTS.md`): trained on 229,703 real phone segments from 5,208 speakers (94 children) then our isolated clips. Unseen real speakers: 51% top-1 / 75% top-3 (v3: 35 / 53). Verification NOT better than v3: accepts 55% of correct at 10-18% wrong accepted. Held-out children (phones cut from words): 51% / 76%. Plateau after 3 rounds. Tiny: 1.15 MB ONNX, 32% / 63%. On HF `listener/v4_tiny/`. MISSES the goal (80% / 85%)
- [x] N1d Website harvest round 2 2026-12-12 (`webharvest/REPORT.md` Round 2): 394 new clips, 6 new speakers (3 UK, 3 unknown, no US), all 47 sounds; thin vowels now 9-10 new clips each, r-vowels still 2-3. NOT heard by anyone; some GitHub audio may be synthetic; NOT yet used in training. Waiting: Kamal listens to the Round 2 section of `webharvest/sample/index.html`
- [x] N2c Listener v5 2026-12-12 (`round2/listener_v4/RESULTS.md` v5.1-v5.5, `v5/T1_errors.md`): direct verifier with hard negatives is NO better (57% of correct accepted at 10% wrong; v4 58%, v3 61%). Half the T1 misses come from one website source whose clips sound like letter names (without it: 64% top-1 / 90% top-3). 15-voice converted data: no effect (earlier gain was a validation leak, now fixed and written down). Tiny 1/3/5 MB: 32-40% top-1, bigger not better. On HF `listener/v5_tiny/`. STILL MISSES the goal
- [ ] N2d Listener next (needs Kamal): real isolated clips from many more speakers incl. children through the app microphone (K4, K8); teacher check of the doubtful website source labels; then retrain
- [x] N3 Tiny speaker 2026-12-12 (`round2/speaker_tiny/RESULTS.md`): 2.06 M params, 4.8 MB fp16 / 9.4 MB fp32 ONNX, 8 ms per sound on CPU. 458 clips, 14 voices. Weak judge cannot rank it against real or Piper. Faults: diphthongs and long vowels, sh ch f; unseen (sound, voice) pair fails (5%). Nobody has listened. Listen: `round2/speaker_tiny/listen/index.html`. On HF: `speaker/tiny_r2/`
- [x] N3b Tiny speaker round 3 2026-12-12 (`round2/speaker_tiny/RESULTS.md`, `export/final3/`): 1,461 clips, 29 voice labels, glide for moving sounds. Weak judge v3: Alice-style 0.48 top-1 (r2 0.42); unseen (sound, voice) 0.22 (r2 about 0.05, real 0.53). Still weak: ear, long i, long e, oi, long a, b, ch, sh; s and f too bright. Nobody has listened. On HF `speaker/tiny_r3/`. Listen page has real / Piper r1 / tiny r2 / tiny r3 columns
- [x] N4 Small Piper speaker 2026-12-12 (`round2/speaker_piper/RESULTS.md`): 19.5 MB int8 ONNX (alba medium quantised; no English x_low base exists). Round 1 causes found: Piper's default noise settings, noisy converted clips, wrong symbol for short e, too few clips. Judge: round 2 0.37/0.73 vs real 0.43/0.75; NOT clearly better than round 1 with calm settings (0.45/0.65). Stops now 0.41 s. Faults: ch k t p hiss, z loses buzz. Nobody has listened. Listen: `round2/speaker_piper/listen/index.html`. On HF: `speaker/piper_r2b/`
- [x] N1b More voices DONE 2026-12-12 (`round2/voices/RESULTS.md`): 15 voices (8 women, 7 men, UK and US, 2 child-friendly), 4725 clips made, 2452 kept (52%), 863 of those marked test. Weakest under conversion: voiced th, v, zh, p, k. Nobody has listened. Listen page: `round2/voices/listen/index.html`
- [x] N5 Tiny listener v3: `round2/listener/export/tiny_distill.onnx` 0.9 MB (to be redone from v4)
- [x] N6 Cross-test 2026-12-12 (`round2/crosstest/RESULTS.md`, page `round2/crosstest/listen/index.html`): listener hears Piper r2b 60% top-1, tiny r3 Alice 51%, real unseen clips 52% (64% without the doubtful source). Piper vs tiny Alice: no measurable difference (inside noise). Tiny's other voices are clearly worse (32-40%). Both fail: b, g, p, ck, j, ch, l, schwa, short oo, short u. Stops are the weak class (each speaker gets 1 of 7). Listener never flags noise, so it cannot judge the noise Kamal heard
- [x] N7 HF private repo has: speaker/piper_r2b, speaker/tiny_r2, speaker/tiny_r3, listener/v3_tiny, v4_tiny, v5_tiny, README with a line per round
- [x] N8 Morning summary given in chat 2026-12-12; pages to hear: round2/crosstest/listen, round2/speaker_piper/listen, round2/speaker_tiny/listen, round2/voices/listen, webharvest/sample (Round 2 part)

Rule: the listener never trains on speaker output; it is frozen when judging. Kamal's ear is the final gate.

## Listener model (Kamal's second goal, added 2026-12-11; PLAN section 13)

Two models: the speaker says the sound, the listener hears a child and says if it was correct.

- [ ] L0 Retrain critic on all adult data, speaker-held-out (critic v2 is being built inside round 1)
- [ ] L1 Add child-like converted voices + mistake examples; test on open child speech
- [ ] L2 Small browser model (ONNX), scored on the shipped path
- [ ] L3 Real child test set (needs K8)
- [ ] L4 Wire into Sound Garden as "confirm when heard"
- [ ] K8 (Kamal) Consent route for recording children: parent consent, withdrawal path, who records

## Next (not started)

- [ ] M1 Record the teacher, ship Plan 0 clips, calibrate gates (needs K4)
- [ ] Harvest pilot: 3 channels, 1 day (needs K1; own videos need K3)
- [ ] M2 / E0 The decisive experiment: Piper fine-tune vs own small model vs voice conversion
- [ ] M3 onward: see PLAN.md

## Log

- 2026-12-11: M0 started. Three builders: spark + Piper, repo + gates, licences.
- 2026-12-11: Kamal listened to `vcreview/sample`: trial voices (open-corpus references) are worse than his Seed-VC Alice takes. Trial clips not used for training; his setup and clean references are the standard.
- 2026-12-11: M0.1 to 0.4 and 0.6 done. Left in M0: 0.5 (consent), 0.7 (recording and review pages), 0.3c (listening).

## Day run 2026-12-12 (Kamal: do not stop)
- [x] D1 Speaker round 4 2026-12-12 (`round2/speaker_r4/RESULTS.md`, review page `round2/speaker_r4/listen/index.html`, reviews go in `round2/reviews/`): stops by listener: Piper 1/7 -> 5/7 (recipe only: shorter stops + gate, all 47: 60% -> 68%), tiny Alice 1/7 -> 3/7. Noise floor gated (tiny -46 dB, Piper -60 dB). ROBOTIC NOT FIXED in tiny: its small sound generator is the cause (real clip through it already sounds degraded). Still wrong: Piper b g; tiny g ck. UNHEARD
- [x] D1b Speaker round 5 (done 2026-12-12: NO tiny vocoder beat r4 on any machine measure; r4 vocoder kept; pitch wobble and lengths fixed; robotic unverified, Piper b g unfixed)
- [x] D1c Speaker round 6 (done 2026-12-12: staged page built; machine listener says the tiny VOCODER alone drops real clips from ~0.85 to 0.17-0.43 accepted; candidate 7c exported to final6, INTERNAL ONLY, trained on ReadingCraft)
- [x] D1d Speaker rounds 7-8 (2026-12-14): joint acoustic+vocoder training is the only change that moved the v6 listener (ok 0.24 internal, 0.17 public-safe; real clips 0.83-0.89). Mel blur fixed without gain. Vocoder still not solved.
- [ ] D1e Speaker round 9: full-size vocoder (BigVGAN-base fine-tune running), fix g zh ng v l quiet-th, ear review of the r8 page
- [ ] D4 BACKUP (first thing when spark returns): training data and big checkpoints exist ONLY on spark. Push registries + cut clips + listener_v6.pt + speaker training sets to a PRIVATE Hugging Face dataset repo (oyekamal/phonics-data, private; ReadingCraft and teacher clips included only because the repo is private; never public).
- [ ] D5 When spark returns: resume listener v7 tiny (runs A/B from step.txt), speaker r7 scripts/resume_all.sh unless the off-spark run already finished
- [x] D2 Listener v6 (done 2026-12-12: target NOT met, 67% correct accepted; tiny students worse than v5 tiny, keep v5 tiny in app): clean the test set, more real isolated speakers from open sources, letter-name and noise negatives; output `round2/listener_v6/RESULTS.md`
- [x] D2b Listener v7 tiny (done 2026-12-14: stricter, much better on phone audio and wrong clips, but accepts fewer clean correct clips than v5 tiny; target not met)
- [ ] D2c Listener v8: raise accept on correct clips without losing strictness (longer run D, combined child+phone verifier, Chaski added-vowel clips as negatives)
- [x] D6 Overnight close-out 2026-12-15: all 6 speaker stages scored (no public stage beats j9pub beyond noise), tiny listener F and X1 exported (default F), F/X1 + j9pub export + internal j9int and v8 teacher T2_12 uploaded to private HF (`listener/tiny`, `speaker/tiny_r9_public`, `internal/`). Machine scores only. Proof: RUNLOG 2026-12-15 afternoon, `round2/speaker_r9/RESULTS.md` section 10
- [ ] D3 Cross-test again with the new listener and new speakers; upload both to HF; loop while scores still move

## Future: reading listener (Kamal, 2026-12-14)
Kamal listened to the early-literacy-screening samples: some clips are not correct, but it is a very good dataset. Idea to keep: train this listener, or a second one, to hear a child do reading tasks (blend sounds into a word, say a word with a sound removed, repeat a made-up word, repeat a sentence) and judge right/wrong, so the app can teach reading, not only single sounds.
- [x] F1 Inspected 2026-12-14: 38,095 labelled clips, 24 kHz. Tasks: nonword repetition 12,589, sentence repetition 9,490, deletion 9,419, blending 6,597. Grades: KG 23,077, G1 9,809, G2 3,954, G3 1,255. Scores: right 17,783, wrong 20,312. No speaker ids in the metadata.
- [ ] F2 Find the true owner and licence (looks like a research competition re-upload; Kaggle tag "MIT" is doubtful). Internal experiments only until cleared.
- [ ] F3 Baseline "word listener": input = audio + expected text, output = right / not sure / wrong; test on held-out clips; compare with the dataset's own scores (some labels may be wrong: Kamal heard incorrect clips).
- [ ] F4 Decide: one listener with two modes (single sound, word) or two small models; size budget for the app.

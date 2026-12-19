# Run log (read this first to resume)

If a session dies, a new one reads this file, then `CHECKLIST.md`, then the newest `RESULTS.md` /
`REPORT.md` in each folder. Nothing important lives only in chat.

## Goal (Kamal, 2026-12-11)

Two tiny models that help a child learn phonics sounds:

1. **Speaker**: given a sound, says the isolated phonics sound correctly (never the letter name).
2. **Listener**: hears anyone say a sound and verifies it: correct / not sure / wrong. It goes into the app.

English first, other languages later. Both must be small enough to run on a phone or in a browser.

## Where things are

| Thing | Place |
|---|---|
| Plan | `PLAN.md` (section 13 = listener) |
| Task list with ticks | `CHECKLIST.md` |
| This log | `RUNLOG.md` |
| GitHub (private) | `Orenda-Project/phonics-model` |
| Hugging Face (private, research tier) | `oyekamal/phonics-models` (local `hf` CLI is logged in as oyekamal) |
| Local repo | `~/Documents/free_work/phonics-model` |
| Spark work folder | `ssh spark`, `~/kamal/phonics-model/` (37+ GB) |
| Kamal's earlier references | `~/Documents/free_work/sound-garden-refs/` (read-only) |
| Phonics Studio local build | `http://localhost:8791`, folder `sound-garden-refs/phonics-studio-local/` |
| Kamal's conversion setups on spark | under `~/kamal/` (`seed-vc-space`, `seedvc-extra`, others; read-only, copy from them) |

Audio and model weights are never in git. They are on spark, and small listening samples are in
gitignored `*/sample/`, `*/listen/`, `*/export/` folders on the laptop.

## Spark folder map (`~/kamal/phonics-model/`)

| Folder | What |
|---|---|
| `.venv-a` | torch, whisper, librosa (general) |
| `.venv-piper` | Piper training at commit eb3006d |
| `probe/`, `e0-mech/` | untuned Piper probe; 30-step mechanics test (4.4 GB, `run/` can be deleted) |
| `refdata/` | 88 real clips (41 human teacher takes, 47 reference course), negatives |
| `webharvest/` | 227 website clips, 12 speaker labels |
| `harvest/` | YouTube harvest, 78 clips, noisy labels: NOT used for training |
| `critic/` | listener v1 (smoke test) |
| `vcreview/` | conversion review; `trial/` clips rejected by Kamal's ear |
| `round1/` | Piper medium fine-tune, 18 GB, `critic_v2/` |
| `round2/data/` | unified dataset manifest + test split (being built) |
| `round2/listener/` | listener v3 and tiny listener (being built) |
| `round2/speaker_tiny/` | own tiny speaker (being built) |
| `round2/speaker_piper/` | small Piper speaker (being built) |
| `round2/voices/` | 12-16 new converted voices (being built) |

## What Kamal decided (his words carry over to any new session)

- Go on harvesting phonics audio from videos and websites, research tier, internal only.
- Use the human teacher clips and ReadingCraft clips for training internally.
- Voice conversion of correct real clips is the main way to make more data. His Seed-VC setup and
  the Phonics Studio methods (kNN-VC, OpenVoice v2, CosyVoice3 VC, Praat shift) are approved by his ear.
- Spark is ours for this training and data creation.
- Overnight 2026-12-11: do not ask questions, keep training both models, use separate agents
  (Sonnet builders, Opus for plans, Haiku critics), keep token use sensible.
- Private Hugging Face model repo; both models tiny.

## What Kamal heard (ear verdicts; the teacher has NOT reviewed any of this)

| What | Verdict |
|---|---|
| Untuned Piper, one sound alone | "awful" |
| Website sample, 92 clips | "these are perfect" |
| His Seed-VC Alice takes and the Phonics Studio converted sets | correct, close to the sources |
| `vcreview/trial` (fresh install, open-corpus reference voices) | worse than his Seed-VC: not used |
| Round 1 Piper | not good: some sounds wrong, noise, some do not match the reference |

## Rules that must not be broken

1. The listener never trains on the speaker's output. It is frozen when it judges or guides the speaker.
2. Tests hold out whole SOURCE clips and voices. Converted clips copy their source's timing, so a
   voice-only split leaks.
3. Machine scores are a progress meter. Only a human listen approves a sound. Say "nobody has listened" when true.
4. Research tier: ReadingCraft-derived and rights-reserved website audio, and any model trained on
   them, stay internal (spark, private repos). Never public, never shipped. A shippable model is
   retrained on clean data only.
5. No real names of people in repo files. No child recordings without a consent step owned by Kamal.
6. Conversion rules (measured): plain Seed-VC for s sh f th h; Seed-VC f0 for v z zh voiced-th;
   never Chatterbox for s; cut the 0.13 s start click; trim stops back to source length; use clean
   12 s studio-quality reference voices and Kamal's own setup.
7. On spark write only inside `~/kamal/phonics-model/`; never touch other people's processes; no sudo.

## Timeline

### 2026-12-11 day
- Research (`research/01..05`), `PLAN.md`, critic round 1 (52 fixes), private GitHub repo.
- M0 setup: inventory (47 sounds), gates v0, licences, spark + Piper, untuned probe, mechanics test passes.
- Harvests: YouTube weak (78 clips); websites good (227 clips, all 47 sounds).
- Existing clips manifest (88 real). Teacher approval marks from old reviews are lost (browser storage only).
- Conversion review: rules in section above.
- Round 1: Piper medium on 244 Alice-voice clips. Judge: 34% top-1 vs real 43% vs untuned 2%. Kamal's ear: not good.
- Second goal added: listener model.

### 2026-12-11 night (overnight run, items N1-N8 in CHECKLIST.md)
Four builders started. Each writes scripts and a results file into the local repo folder named below.

| Job | Checklist | Writes results to | Done when |
|---|---|---|---|
| Unified dataset + negatives + listener v3 + tiny listener | N1, N2, N5 | `round2/data/STATS.md`, `round2/listener/RESULTS.md`, `round2/listener/export/` | results files exist |
| Tiny speaker, own design, under 10 MB | N3 | `round2/speaker_tiny/RESULTS.md`, `export/`, `listen/index.html` | results file exists |
| Small Piper speaker, about 20 MB, with round 1 diagnosis | N4 | `round2/speaker_piper/RESULTS.md`, `export/`, `listen/index.html` | results file exists |
| More voices: 12-16 characters x approved clips | N1b | `round2/voices/RESULTS.md`, `listen/index.html` | results file exists |

Still to do after they land (lead does these):
- N6 Cross-test: frozen listener scores both speakers against held-out real clips; a separate harsh
  critic (Haiku) reads the numbers and names the biggest gap. Retrain listener with the new voices if
  it finished before they landed.
- N7 Upload best speaker + listener ONNX to `oyekamal/phonics-models` (`speaker/`, `listener/`),
  add a round line to its README (date, size, data, scores, who listened).
- N8 Morning summary for Kamal with the listening pages.
- Commit text results with explicit paths (`git commit -- <paths>`), never audio or weights.

## How to resume if everything stops

1. `cd ~/Documents/free_work/phonics-model && git pull && git status` (uncommitted results from builders may be present: read them, commit text only).
2. For each row of the night table: does its results file exist locally?
   - Yes: read it, tick the checklist, go on to N6-N8.
   - No: `ssh spark 'ls -lt ~/kamal/phonics-model/round2/<folder> | head; nvidia-smi'` to see how far it got
     (logs and checkpoints are there). Start a new builder for that job and tell it to continue from
     what is in the folder, with the same brief (the briefs are summarised in the table above and the rules section).
3. Check nothing of ours is stuck on the GPU: `ssh spark nvidia-smi` and look only at processes under `~/kamal/phonics-model`.
4. Then continue the checklist from the first unticked N item.

## Open items for Kamal (not blocking tonight)

K2 consent of the human-clip speaker for training use; K4 book the teacher (recording + review);
K5 Piper GPL question; K6 public or not; K8 consent route for real children's recordings (needed
before the listener may tell a child "wrong"). The teacher has not reviewed any clip or model output.

## Log entries (append below, newest last)

- 2026-12-11 night: RUNLOG created. Four builders running. HF repo created, only a README in it.
- 2026-12-12 early: N1 dataset + listener v3 landed. Listener weak (35% top-1 on unseen speakers; converted voices do not help it generalise). Cause: too few REAL speakers per sound (about 6 clips each). Started listener v4: pretrain on thousands of real speakers from open aligned speech, reuse the Sound Garden checker work under ~/kamal/sound-garden-judge and sound-garden-listen. Scorer for speaker builders: `round2/listener/scorer.py` (v3).
- 2026-12-12 about 01:00: all four builders were stopped by the 5-hour usage limit (not failures; spark jobs kept running). All four resumed by message after the reset. Listener v4 had only just started. If stopped again: resume the same agents by message, or start new builders that continue from the spark folders.
- 2026-12-12 night: voices job done. 2452 kept clips in 15 voices at `round2/voices/manifest.jsonl` (spark + local text copy). Method per class: plain Seed-VC for stops, unvoiced fricatives, vowels; Seed-VC f0 for v z zh voiced-th; OpenVoice v2 for nasals l r w y. Not yet heard by anyone.
- 2026-12-12 about 01:30: Piper speaker round 2 landed (19.5 MB int8). Not clearly better than round 1 with calm synthesis settings by the judge. Uploaded to HF `speaker/piper_r2b/` and tiny listener v3 to `listener/v3_tiny/` (interim). 30 GB on spark in round2/speaker_piper. Still running: tiny speaker, listener v4.
- 2026-12-12 about 02:30: tiny speaker landed (4.8 MB fp16), uploaded to HF `speaker/tiny_r2/`. Sound identity not good enough (diphthongs, unseen voice pairs). Resumed the same builder for round 3 on the 15-voice set. Still running: listener v4.
- 2026-12-12 about 04:00: listener v4 landed. Better at naming (51% vs 35%) but verification no better, plateau. Tiny v4 1.15 MB on HF. Scorer for speakers: `round2/listener_v4/scorer.py` (big weights 633 MB on spark only). Running: tiny speaker round 3. Started: website harvest round 2 for more real isolated speakers.
- 2026-12-12 about 05:00: tiny speaker round 3 landed and is on HF `speaker/tiny_r3/`. Better on unseen voice pairs, moving sounds still unsolved. It was scored with listener v3 (v4 scorer exists now at round2/listener_v4/scorer.py: rescore next). Running: listener v5, website harvest round 2.
- 2026-12-12 about 06:00: website harvest round 2 landed: 394 clips, 6 new speakers, unheard, kept OUT of training until Kamal listens (round 1 website clips were approved by his ear; these are not). Running: listener v5.
- 2026-12-12 about 08:30: listener v5 landed. Verifier no better than v4; plateau is data, not model (too few real isolated speakers; one test source has letter-name clips; UK source uses different vowel labels). 15-voice data gave nothing (earlier gain was a leak of validation speakers into training: fixed). Tiny 1/3/5 MB on HF `listener/v5_tiny/`. Started N6 cross-test builder: output will be `round2/crosstest/RESULTS.md` + `round2/crosstest/listen/index.html`. Nothing else running.
- 2026-12-12 about 09:00: N6 cross-test done (`round2/crosstest/`). No measurable difference between Piper r2b and tiny r3 Alice by the listener; stops fail in both; neither is at the level of real clips for sure because the listener is too weak to say. Overnight run finished: N1-N8 ticked. NOTHING is running on spark. Next step needs Kamal's ear on the pages listed under N8, then: fix stops in the speaker (more real stop takes, K4 teacher recording), real multi-speaker clips for the listener (N2d).
- 2026-12-12 morning: Kamal said keep going, do not stop. Started two builders: speaker round 4 (stops fix, `round2/speaker_r4/`) and listener v6 (more real speakers + negatives, `round2/listener_v6/`). Standing rule: do not stop to wait for Kamal's ear; keep looping builder -> listener judge -> fix biggest gap, and leave listening pages for him.
- 2026-12-12 midday: Kamal's ear on round 2/3 speaker outputs: STILL ROBOTIC, NOISE IN BACKGROUND. He asks why output does not sound like the correct human and ReadingCraft clips. Answer given: they are the core training data, but 88 clips is tiny and most training audio was converted voices that carry artefacts. Speaker round 4 builder told: quality equal priority to stops: measure noise floor and naturalness, copy-synthesis test, train on cleanest tier only, vocoder from clean open studio speech, fp32 vs int8, silence gate. Tiny listener v5 3 MB on approved clips (seen in training): ReadingCraft 97% accepted, human 87%.
- 2026-12-12 afternoon: speaker round 4 landed (`round2/speaker_r4/`). Stops much better by the listener in Piper (5 of 7), partly in tiny. Noise floor fixed by gating. Tiny still robotic: cause is its vocoder (copy-synthesis of real clips already degraded). Exports: `round2/speaker_tiny/export/final4/`, `round2/speaker_piper/export/piper_phonics_r2b_int8_r4.onnx` (same weights as r2b, new recipe). On HF: speaker/tiny_r4, speaker/piper_r4. New review page format (reference first, verdict + comments, download review to `round2/reviews/`): builder `round2/speaker_r4/scripts/build_review_page.py`: USE IT FOR EVERY ROUND. Running: listener v6. Starting: speaker round 5 (vocoder).
- 2026-12-12 afternoon: Kamal's EAR REVIEW of round 4 saved: `round2/reviews/speaker_r4_review_2026-12-12.json` (188 rows). Piper r4: 12 correct / 29 close / 6 wrong (b, g, quiet th, n, ng, long oo); tiny r4: 3 / 35 / 9 wrong (ck, g, sh, quiet th, v, z, zh, ng, l). Robotic ticked on about half the clips in BOTH models. Schwa too long. Sent to speaker round 5 builder (target = his verdicts) and listener v6 builder (use as held-out test of the listener against his ear).
- 2026-12-12 afternoon: Kamal gave a Kaggle login (token kept only at ~/.kaggle/access_token on his laptop, chmod 600; NEVER put it in the repo or save it on spark: pass over stdin: `ssh spark 'read -r T; KAGGLE_API_TOKEN=$T ...' < ~/.kaggle/access_token`; kaggle CLI is in spark .venv-a). Downloading on spark to data/kaggle/: Chaski phoneme project (CC BY 4.0, ~1,900 isolated IPA phoneme recordings, many speakers: the one he asked for), NNCES children corpus (CC0, 50 children 8-12), a small pronunciation-assessment set, a dictionary word-audio set (doubtful licence, internal only). Log: data/kaggle/dl.log. Listener v6 builder told to use them. Laptop disk is 99% full (8 GB free): keep big data on spark.

## 2026-12-12 midday: listener v6 landed
- Both builders died once on a network error (EAI_AGAIN) and once stalled on passive waiting; resumed with SendMessage. Lesson: tell builders to use blocking ssh waits.
- Listener v6 (big, with Chaski + Hillenbrand vowels + web arms + per-sound verifier): cleaned test (76 clips, 2 speakers) top-1 66, correct accepted 67% (57-77) at 5% wrong accepted; letter names rejected 94%. Target 80% NOT met. v4 was 34%, v5 54% on the same test.
- Chaski = 54 speakers, 840 clips, 12 consonants only (not all 47). Held-out Chaski speakers: top-1 95, accepted 43% (thresholds too strict for phone audio).
- Against Kamal's ear review: accepts 0 of 35 "wrong", 63% of 27 "correct", 25% of 126 "close".
- Tiny v6 1/3 MB are WORSE than v5 tiny 3 MB (3500 steps, wrong teacher). App keeps v5 tiny. Big model only on spark: round2/listener_v6/export/listener_v6.pt (and _c3.pt).
- NNCES children set was reported "not downloaded" by the builder but it IS complete on spark (12 GB); unused so far. Assessment set has no audio. US word set skipped (licence doubt).
- Next: D2b listener v7 (proper tiny distil, phone-audio thresholds, NNCES, UK voice); speaker r5 still training vocoders.

## 2026-12-12 afternoon: speaker r5 landed
- Vocoder ladder (r4, retrain on clean speech, 2x, 4x, HiFi-GAN V3, iSTFTNet, source-filter): none beat r4; UTMOS ~1.4 for all vs 1.94 real. Runs were stopped at ~6k of 12k steps (shared GPU), so not a full-budget test. r4 vocoder kept.
- Changed: pitch wobble 224 -> 155 cents (real ~146), schwa/short-oo shortened, Piper length-only recipe pass. Listener top-1 0.60 -> 0.62 (noise).
- Finding: machine measures (UTMOS etc.) do NOT predict Kamal's "robotic" ticks. Only his ear can judge robotic. Stop optimising UTMOS.
- Chaski gave the speaker 272 clean clips but no g, th, ng, v, z, zh.
- Export: speaker_tiny/export/final5 (fp16 4.79 MB) -> HF speaker/tiny_r5. Page: round2/speaker_r5/listen/index.html (55 cards).
- Next (D1c): staged listening page to locate the robotic source; Piper b/g retrain.

## 2026-12-12 midday: speaker r6 landed (spark rebooted ~11:55, no files lost; listener v7 builder restarted its runs)
- Staged page round2/speaker_r6/listen/index.html: real -> real through vocoder -> training clip -> model output, for Kamal to say where robotic starts.
- Key machine finding (listener v6 verifier): real clips 0.83-0.89 accepted; SAME clips through the tiny vocoder only 0.17-0.43; tiny r5 output 0.19. So the vocoder is the measured bottleneck (r5 ladder runs were all half-trained tiny ones).
- Acoustic mel is flatter than targets (0.43x roughness); r5 pitch smoothing removed micro-variation (0.57x real), fixed-seed jitter restores it.
- Candidate 7c (real-only fine-tune + sharper mel): top-1 0.43 / ok 0.32 vs r5 0.40 / 0.19 -> final6. INTERNAL ONLY (ReadingCraft clips in training; memorises few real clips).
- Piper: higher noise made it worse; b fixed only by strong retrain which broke ch; g not fixed; not exported.
- Robotic meter: best single measures AUC 0.74-0.78 on Kamal's ticks, ~0.67 cross-validated; relative meter only.
- Next D1d: pretrained full-size vocoder copy-synthesis test, then distil.

## 2026-12-12 15:00: speaker r7 PARTIAL, spark OFFLINE since ~13:10
- Spark unreachable (tailscale "offline"); not ours to restart. Listener v7 runs A/B/C (tiny distil from v6 c5; B and C include NNCES children) and speaker r7 student vocoders were mid-training. r7 students had no checkpoint (lost ~800 steps).
- r7 ceiling test DONE (listener v6 verifier-ok on real clips, human/ReadingCraft): real 0.83/0.89; our tiny vocoder 0.17/0.43; HiFi-GAN universal 0.74/0.83; BigVGAN v2 0.74/0.89; BigVGAN base 0.74/0.87; Vocos 0.57/0.85; Griffin-Lim 0.61/0.80. A ~14 M-param vocoder keeps the score; int8/fp16 cost nothing. Listener also passes Griffin-Lim, so this is necessary, not proof.
- BigVGAN behind the r5 acoustic model: ok 0.02 -> the blurred predicted mel is the next limit (vocoder must be trained on predicted/degraded mels, or acoustic model sharpened).
- HiFi-GAN universal weights: licence not stated on the mirror -> unverified for shipping. BigVGAN is MIT.
- RESUME when spark is back: round2/speaker_r7/scripts/resume_all.sh, then eval_rungs.sh p176 p248 p352 h512, collect_r7.py + r4 build_review_page.py, export7.py. Listener v7: restart train_tiny7.py from checkpoints (see round2/listener_v7/scripts, logs).

## 2026-12-12 15:10: listener v7 INTERIM (spark offline, hard-rebooted twice today)
- Tiny distil A/B stopped at step 2500/8000; checkpoints on spark only. Resume: train_tiny7.py --init A --start $(cat runs/A/step.txt) (B same with --packs work/nnces), then export_tiny7.py, eval_model7.sh, make_export7.py, report7.py, rewrite RESULTS.md.
- Calibrated big model (v6 c5): T1c 74% accepted / 7% wrong; Chaski held-out 56% / 14%; NNCES child cuts 43% / 9%. Chaski ceiling is NOT thresholds: clips with consonant + added vowel are labelled correct there (Chaski "correct" != teacher ruling).
- NNCES: CC0, 43,512 phone cuts, 50 children (35/5/10 split). Child-trained verifier: child accept 43% -> 71% at 11% wrong, but Chaski falls 56% -> 33%. Labels not ear-checked.
- US-words Kaggle set: skipped for good (scraped from a commercial site).
- Ear agreement (big + new verifier): accepts 59% of Kamal's correct, 28% close, 3% wrong.
- Target (80% at 10%) still not met by any model.

## 2026-12-12 ~15:30: spark still offline; training moved off spark
- Kamal: "keep the training going", "DO NOT STOP". Speaker r7 builder resumed with orders to train the student vocoders on Colab (owner's account) or the laptop T2000, with public weights/speech and local non-ReadingCraft, non-teacher clips; meter = local v5 tiny listener until spark returns.
- Listener v7 tiny cannot move: teacher model (644 MB) and data are only on spark. Waits for spark (watcher running).
- Risk found: all training data and big checkpoints live only on spark. Added D4 (private HF dataset backup) as the first job when it returns.

## 2026-12-12 RULE from Kamal: keep spark safe, no extra load
- On spark: ONE of our training jobs at a time, 2-4 data workers, check load first, checkpoint often. No parallel ladders there (we had 7 runs with 8 workers each when it crashed). Extra runs go to Colab or the laptop.
- When spark returns: do D4 backup first (light: file copy), then resume listener v7 run B only (the one with children's data); run A after it, not beside it. Do NOT run speaker r7 resume_all.sh there (it starts four trainings).

## 2026-12-12 Kamal: "when spark is live start the training, speaker and listener"
- Supersedes my "no speaker training on spark" note, within his light-load rule. Plan when the watcher fires:
  1. uptime + nvidia-smi check; D4 backup (file copy).
  2. Listener v7: ONE run (B, with children's data) from runs/B/step.txt, --workers 3.
  3. Speaker r7: ONE student vocoder run (the ~13 MB pruned rung), --workers 3, checkpoints every 500 steps. Not resume_all.sh (four runs).
  So at most 2 of our jobs on spark at once; further rungs go to Colab/laptop or wait their turn.

## 2026-12-12 evening: speaker r7 first rung done ON THE LAPTOP (spark offline since 13:10)
- p352 student vocoder (13.3 MB fp16, 8000 steps, laptop T2000; Colab refused a GPU). Copy-synthesis keeps real clips (v5 tiny listener ok 0.91/1.00) but v5 tiny cannot tell old vocoder from new, and the r6 robotic meter says p352 is WORSE than the old one (0.65 vs 0.49). Behind the r5 acoustic model: 0.55/0.72 vs r5 0.57/0.74. So by machine scores: no gain; blurry acoustic mel is the limit. Only Kamal's ear can settle it.
- Whole speaker with p352: 14.7 MB fp16 / 8.1 MB int8, ~10x slower on CPU than r5 (RTF ~0.6).
- Export round2/speaker_tiny/export/final7 (ONNX surgery on final5). Page round2/speaker_r7/listen/index.html (47 sounds: reference, r5, r7; 10 sounds with old-vs-new copy pairs).
- p248 (6.7 MB) training on the laptop, ETA ~21:30. Scratch: /tmp/claude-1000/s/305642130852/scratchpad/r7 (ck_p352.pt).
- Next biggest gap: the acoustic model's flat mel (sharpen it / train it with a GAN on mels / predict residual detail), not the vocoder.

## 2026-12-12 20:25: Kamal: stop training on the laptop, wait for spark
- Killed p248 (6.7 MB vocoder) at ~step 2,700; checkpoint at step 2,500 kept: /tmp/claude-1000/s/305642130852/scratchpad/r7/ck_p248.pt (scratchpad can be cleared by a reboot; ck_p352.pt there too, already exported as final7).
- RULE: no training on Kamal's laptop without asking first. Laptop disk 1.8 GB free.
- Everything is paused for spark. Watcher b72eqree5 fires when spark answers. Then: load check, read system logs for why it went down, D4 backup, ONE listener v7 run (B from step.txt, 3 workers) + ONE speaker run, light.

## 2026-12-14 10:00: spark is BACK (up since 2026-12-12 22:48); training restarted, light
- Why it went down: three boots on 12-12 ended with no shutdown lines in the journal (11:53, 12:19, 13:07) = hard crash or power cut, not a clean shutdown by a person. The GPU driver logged "Out of memory" errors the night before (12-11 23:37, 23:52). Consistent with our overload exhausting the shared memory pool; not proven (no OOM-killer line at the crash moments).
- Files intact: listener_v6.pt, v7 runs A (2500) / B (3000) / C (1000).
- Started: listener v7 run B from step 3000 (nice 10, 3 workers, with NNCES children). Run A/C NOT started.
- Started: speaker r8 builder (fix the acoustic model's blurred mel: mel GAN, bigger model, joint fine-tune with p352) under the rule ONE training at a time, 3 workers.
- D4 backup still owed.

## 2026-12-14 11:10: load rule relaxed by Kamal ("if no one is using spark why dont you use them")
- Spark state: 80 GB of 121 GB free, GPU 92% busy with our one speaker run, others' jobs tiny (0.5 GB GPU).
- New rule: up to 2 runs per builder (max 4 of ours), 4 workers each, nice 10, keep >= 50 GB available, stop newest run under 40 GB, checkpoint every 500 steps. Both builders told.
- Listener v7 run B finished 8000/8000; builder resumed to score/export it and start the next run.
- Speaker r8: candidate c (joint acoustic + vocoder) at 2000 steps: v6 verifier-ok 0.23 vs 0.13-0.16 for others (first real gain). p352 vocoder alone is weak by the v6 listener (0.26/0.50 on real clips vs BigVGAN base 0.74/0.87).

## 2026-12-14 midday: listener v7 tiny (run B, with children) scored
- v7 tiny 3 MB vs v5 tiny 3 MB. Clean T1c: top-1 51 vs 51; calibrated accept 45% at 8% wrong vs 58% at 17% wrong. Held-out Chaski phones: top-1 88 vs 10; accept 38% at 15% wrong vs 7%. Held-out NNCES children: 36% at 7% vs 35% at 11%. Calls 73% of wrong clips "wrong" (v5 45%).
- Kamal's ear clips: v7 accepts 59% of his correct, 9% of his wrong; v5 78% / 26%.
- Verdict: v7 tiny is stricter and far better on phone audio; accepts fewer correct clean clips. Not a clear replacement for v5 in the app yet. Target 80% not met (big model calibrated 74%).
- Datasets in run B: Hillenbrand vowels, web arms r2+r3, Chaski train arm, stage-1 replay (speechocean762, Common Phone), NNCES children (43,512 cuts; 31,831 from 35 train children).
- Run D (B + 6000 steps, lower LR) training. Export in round2/listener_v7/export -> HF listener/v7_tiny.

## 2026-12-14 afternoon: second Kaggle search (Kamal asked)
- ~185 queries, ~45 datasets inspected: NO other real isolated English letter-sound set on Kaggle besides Chaski. Report: research/06-kaggle-search-2.md.
- Downloading to spark data/kaggle/ (log dl2.log, ends ALLDONE2): phoneme-sound-collection (1.3 MB, 43 ARPAbet clips, GPL-3, origin unknown, listen first), hindi-a-z letters (21 MB, CC BY-NC-SA: letter-NAME negatives), l2-arctic + labels (CC BY-NC original: internal training only), early-literacy-screening (6 GB, licence doubtful, verify content first). speechocean762 is already in stage 1.
- Licence note: NC/doubtful sets = internal research tier only, never in a shipped model's training without checking.

## 2026-12-14: Kamal's ear: Kaggle phoneme-sound-collection = real human, CORRECT
- 43 clips approved (overall verdict, see round2/reviews/kaggle_phoneme_sound_collection_2026-12-14.md). Add as an approved real source for listener positives and speaker targets / voice-conversion sources. Licence GPL-3.0, origin unknown: internal until checked.
- Early literacy screening (6 GB, downloading): children doing blending / deletion / nonword / sentence repetition with right-wrong scores; NOT isolated sounds; looks like a competition re-upload, licence doubtful -> internal only. Preview: round2/kaggle_preview/listen/els.html.

## 2026-12-14 afternoon: Sound Out audio refresh started (separate agent, separate repo)
- Kamal: update Sound Out with the correct sounds and words in one consistent voice via speech-to-speech; save current audio in a separate branch; gauntlet loop; add in-app update; Sound Out first, Sound Garden after.
- Builder works in ~/Documents/free_work/sound-out on branch audio-refresh-2026-12; archive branch audio-archive-2026-12-14. Outputs: plan/audio-refresh/{AUDIT.md,RESULTS.md,listen/index.html}. No merge, no Pages deploy, no Play upload until Kamal's ear review.
- Sources: human teacher clips (public-approved) first, Kaggle phoneme collection (GPL-3.0, origin unknown) where needed, ReadingCraft only as local reference, never shipped. VC into the app's River voice on spark, one light inference process at a time.
- Phonics-model training continues in parallel (speaker r8: p_joint + BigVGAN-base fine-tune; listener: runs D and E + diagnosis of why v6 rejects approved clips).

## 2026-12-14 14:40: speaker r8 landed
- v6 big listener, 5 voices, verifier-ok: r5 0.08; r5+p352 0.16; mel GAN / bigger model 0.07-0.14; joint fine-tune c (INTERNAL, saw ReadingCraft/teacher) 0.24; joint p (public-safe) 0.17. Real clips 0.83-0.89.
- Copy-synthesis of real clips: p352 0.26/0.50, c's vocoder 0.48/0.70 (inflated, seen), public-safe joint vocoder 0.65 on unseen ReadingCraft. High-band energy: r5/r7 short on fricative hiss (40% vs 51-54% real), c recovers it (50%). Kaggle clips narrowband (0.2% above 6 kHz), EH=EY and Z=ZH duplicates dropped.
- Still wrong in every row: g, zh, ng, v, l, quiet th.
- Exports: speaker_tiny/export/final8 (INTERNAL ONLY) and final8_public; 14.7 MB fp16 / 8.1 MB int8. Page round2/speaker_r8/listen/index.html.
- Another team started a LoRA training on spark at ~14:30 -> we dropped to one listener run (E; F paused) and one speaker run (bb_kaggle BigVGAN-base fine-tune).

## 2026-12-14 evening: Sound Out refresh, ear review applied
- Kamal's ear on 43 sounds x (old, new, new2): old 31 correct, new 24, new2 18. Machine checks had passed all 43 new clips; his ear failed 19. Rule now: a sound changes only if his ear rated the replacement better.
- Wired on sound-out branch audio-refresh-2026-12 (48a5d2d9): 29 new, 2 new2 (uw, h), 12 old kept. 36 of 43 ear-correct. Open: uh, iy, uw, ao, aa-r, f, th (21 fresh takes on the page, unwired).
- Level 2-4 voice conversion: 398 of 4,082 done, 260 passed Whisper (65%), rest keep old. Not one voice yet.
- In-app update done (v1.2.0 / vc 6), regression green, debug APK built. No merge/deploy/Play.
- Listener run E (+letter names, L2-ARCTIC, phoneme collection): T1c 47% accept / 8% wrong; Chaski 46%; children 40%. Run F (+61k early-literacy cuts) training. Speaker r9 (BigVGAN-base full fine-tune) running.

## 2026-12-14 night: overnight queues on spark (run without laptop, deadline 2026-12-15 11:00 PKT)
Kamal away until 11:00. Three self-running jobs on spark (setsid nohup, checkpoint every 500 steps, wait if free memory is low, crashed stage is logged and skipped):
- Speaker: `round2/speaker_r9/scripts/overnight_queue_live.sh` (pid 3343435). vpub done 18:39 -> j9pub joint public-safe 9000 steps -> vint -> j9int -> j9pub_x1.. extensions. Status: `speaker_r9/logs/overnight_status.log`. The dry-run "vint exit 2" was only the dry-mode `--g_start 0` flag, not a real fault.
- Listener tiny: `round2/listener_v7/scripts/queue7.py` (pid 3330489). F scored, G done (3 MB T1c 45/7, Chaski 48/17, NNCES 40/8), H 5 MB 10000 steps, I, then X extensions. Status `listener_v7/logs/overnight_status.log`, numbers `logs/overnight_results.md`. F chosen as v7 export (commit 824c12d); F ONNX not yet on HF.
- Listener big teacher v8: `round2/listener_v8/scripts/runner8.py` (pid 3625452), from v6 c5 + early-literacy, L2-ARCTIC, NNCES train, approved clips x8, letter names, low-pass and length augmentation. INTERNAL ONLY (non-commercial data). Status `listener_v8/logs/overnight_status.log`, numbers `logs/overnight_results.md`.
Morning: read the three status logs, pull results text, score speaker stages with the v6/v8 listener, build the listening page, upload F and r9 exports to HF, tick D1e/D2c as far as earned.

## 2026-12-14 night: speaker round 9 result (machine scores only, nobody has listened)
- Keep BigVGAN base in its own 8 kHz-fmax mel; acoustic model moved to it. Public-safe vocoder fine-tune `vpub` (6000 steps) is at real-clip level on all four sets (verifier-ok 0.74/0.85/0.49/0.66 teacher/ReadingCraft/Chaski/web vs real 0.83/0.89/0.48/0.66).
- Joint public-safe speaker `j9pub`: verifier-ok 0.16, top-1 0.24 over 5 voices: NO gain over round 8 (0.17/0.29 public, 0.24/0.32 internal). zh and v improved a little; g, ng, l, quiet th still wrong. Bottleneck is now the acoustic model and too few real clips of those sounds, not the vocoder.
- Export `round2/speaker_tiny/export/final9_public` 30.9 MB fp16 / 17.0 MB int8, but about 5x SLOWER than real time on one laptop thread (round 8 student was 0.24). Not app-ready. int8 not verified by ear.
- Internal `vint`/`j9int` still training in the overnight queue; no `final9` internal export yet. Listening page `round2/speaker_r9/listen/index.html` (public rows only). Not uploaded to HF yet.
- Correction to round 8: bb_s1000 and bb_kaggle trained on the teacher clips, so their teacher-row score was not held out, and the two are the same step-1000 file.

## 2026-12-15 morning: overnight listener results (machine scores, nobody has listened)
- Big teacher v8 (accepted/wrong %): T1c clean 68-70/5, phone-sim 51/6, Chaski 53-57/15, NNCES children 71-74/11-12. v6: 74/7, 58/9, 56/14, 43/9. Verdict: NOT a v6 replacement; big gain on children only; flat from step 6000 to ~30000 (extensions were wasted). Internal only (non-commercial data). Eval failed all night on a `lib6` import path bug in verify8.py; fixed 07:15, snapshots scored after.
- Tiny queue: best X1 3 MB T1c 57/9, Chaski 49/18, NNCES 49/10 (wrong-accept over budget on Chaski); X2 55, X3 49: peaked at X1. Cleaner: X 5 MB runs T1c 50-51/6-7. Shipped export still run F. None reaches 80%.
- Lesson: score the first extension before queuing more; stop after two flat scores.
- Next for listener (D2c): the gap is adult correct clips rejected; needs more correct adult isolated-sound recordings or a different method, not more steps. Tables: round2/listener_v8/RESULTS.md, round2/listener_v7/RESULTS.md.

## 2026-12-15 afternoon: overnight close-out (machine scores only, nobody has listened)
**Speaker (listener v6, 5 voices x 47 sounds, n=235, se about 0.025).** Stage / data / steps / ok / top-1: j9pub public 9000 0.166/0.243; x1 +3000 0.191/0.281; x2 0.191/0.268; x3 0.187/0.260; x4 0.196/0.285; x5 0.196/0.247 (all public); j9int INTERNAL 8000 0.221/0.345. r8 public 0.17/0.29, real clips 0.83-0.89 (0.48 phone, 0.66 web). Paired diff vs j9pub: x4 +0.030 +/- 0.020 ok. **No public stage beats j9pub beyond noise; only the internal j9int is near significance.** Still 0/5 voices: g, quiet th, voiced th, long oo, qu, ng, l and about 20 more; zh/v partly (j9int fixes zh, loses v). `vint` is a vocoder only: not scored as a speaker. Tables: `round2/speaker_r9/RESULTS.md` section 10.
**Listener tiny 3 MB (accepted/wrong %, T1c | phone-sim | Chaski | children | top-1):** F 49/7 36/8 40/15 40/8 51; G 45/7 36/8 48/17 40/8 49; I 53/9 43/8 42/16 39/8 54; X1 57/9 47/9 49/18 49/10 50; X2 55/9 43/9 46/17 51/11 53; X3 46/8 37/7 43/16 43/8 51; X4 49/8 41/7 36/13 42/8 50; v6 big 74/7 58/9 56/14 43/9 67. None near 80%. X1 over the 10% wrong budget on Chaski (18, F 15): default stays F. **Licence flag: F and X1 were trained on L2-ARCTIC (NC), Hindi letter names (NC-SA), early-literacy (doubtful), phoneme set (GPL, origin unknown): research tier, cannot ship yet.**
**Listener big v8 (T1c | phone | Chaski | children | top-1):** T1 70/5 51/6 46/13 73/12 67; T2_12 (kept) 70/5 51/7 53/15 73/11 72; T2_13 71/5 51/6 57/15 72/11 74; T2_14 68/5 51/6 57/16 72/11 72; T2_15 67/5 51/6 55/15 72/11; v6 74/7 58/9 56/14 43/9 67. Flat; only children improve. Internal only.
**Upload (route: laptop token passed over ssh stdin to spark, never stored on spark; big files go spark -> Hub directly; repo `oyekamal/phonics-models` confirmed PRIVATE first):** `listener/tiny/F_3mb`, `listener/tiny/X1_3mb` (3.0 MB onnx + thresholds, scorer, sids.json), `speaker/tiny_r9_public` (30.9 MB fp16, 17.0 MB q8, meta, say_example), `internal/speaker_j9int/j9int.pt` (725 MB), `internal/listener_v8_teacher/{final.pt 1.27 GB, verifier.pt 10.9 MB, calib json}`, `internal/README.md`, root README section "Update 2026-12-15". Script `round2/hf_upload_2026-12-15.py`, text `round2/HF_README_2026-12-15.md`. Staging on spark `~/kamal/phonics-model/hf_stage/` (safe to keep).
**Listening page for Kamal:** public web reference first, then j9pub_x4, then j9pub, Correct/Wrong + comment + copy/download: built from `round2/speaker_r9/listen_cfg_r9b.json` with `scripts/build_review_page_r9b.py` (mp3 mono, 47 sounds, 141 clips).
**Resume:** nothing is training. Speaker: more real clips of g, ng, quiet th, l, v (teacher recording), then retrain j9pub; distil BigVGAN (RTF 5 now) only if the ear likes it. Listener: needs more correct adult isolated-sound recordings (not more steps); the licence decision on NC/doubtful sets decides what can ship. Leftover checkpoints (not deleted): spark `round2/speaker_r9/ck/`, `round2/listener_v8/runs/`.

## 2026-12-15 afternoon: speaker round 10 started (Piper/VITS on VCTK + isolated, spark `round2/speaker_r10/`)
- Data: VCTK 0.92 (CC BY 4.0 verified on the DataShare record, see round2/speaker_r10/DATA.md): 109 speakers, 16.07 h, 16,092 utts; plus the 1,040 round-9 public isolated clips (5,544 rows with repeats; 18 wrong sounds x8, others x4). Flags in the id string: 250 alone, 251 word.
- Route: Piper-medium VITS multi-speaker (132 speakers), warm start from the alba medium checkpoint, learned alignment (MAS), lr 1e-4, batch 32, no MRD in run A. 8000 steps, checkpoint every 500, about 2.2 s/step when the GPU is quiet.
- Resume: `cd ~/kamal/phonics-model/round2/speaker_r10; setsid nohup nice -n 10 bash scripts/train10.sh A $PWD/data/mix/metadata_A.csv NONE 8000 32 1e-4 1e-4 --ckpt_path runs/A/ckpts/stepN.ckpt > logs/train_A.log 2>&1 < /dev/null &`
- Score a snapshot: export (`python3 -m piper_tts.train.export_onnx --checkpoint X --output-file Y.onnx`, copy runs/A/en_GB-r10A.onnx.json to Y.onnx.json), then `python scripts/eval10.py Y.onnx OUT <speaker> [--stops-schwa]` and `bash scripts/score10.sh OUT`.
- Checker rule: v6 verifier raw score, old threshold 0.698 and provisional recalibrated 0.380 (24/29 correct, 3/18 wrong accepted on round 9 x4; fitted on the same labels); espeak wav2vec2 not used (AUC 0.58).
- Load rule: other users' jobs are on the GPU, so one run only.

## 2026-12-15 afternoon: vc_aug, more voices from our best sounds (machine-filtered only, nobody has listened)
- Built `round2/vc_aug/` (scripts, manifest, summary, README; audio stays on spark `~/kamal/phonics-model/round2/vc_aug/`). 64 sources (40 ear-approved Sound Out clips + 24 public human reference clips, licence unverified) x 6 VCTK voices (p225 p236 p266 female; p226 p243 p263 male; CC BY 4.0) = 618 conversions with the round-5 per-class recipe; weak unvoiced sounds also kNN-VC, Praat shift and a no-conversion EQ control. No failures.
- Machine pre-filter (duration band, clipping, HNR drop, voicing, v6 >= 0.38 or not worse than source): 320 of 618 pass; 204 of 462 neural takes; the EQ control and Praat shift pass most because they barely change the audio. No neural take passes for l, m, n, schwa, short e, short o, short oo, t. Details `round2/vc_aug/summary.json`.
- Bug caught and redone: the first check used `e.max() - floor` (floor -40), so no clip was trimmed and every duration was wrong. Old files kept as `checks_bug1.jsonl`, `manifest_bug1.jsonl`, `final_bug1/`.
- Ear page: spark `round2/vc_aug/review/index.html` (185 clips, 44 sounds, 2.2 MB), copy at the scratchpad path given to Kamal. localStorage key `vc_aug_v1`. Pasted result goes into `apply_review.py` -> `approved.jsonl` (web clips held back until their licence is cleared).
- Resume: `round2/vc_aug/README.md` "Resume". Next: Kamal's ear review; then only approved takes go to the speaker builder; stop any model/sound combination after two rounds with no ear-correct take.
- 14:25 load rule hit (34 GB available, teammate GPU job): stopped B (MRD) and C (ratio/vc_aug from alba), checkpoints kept. Started G: fine-tune from A step 3500 on metadata_G (VCTK 16,092 : isolated 4,741 = 3.4:1; includes aug_safe 2,507 once and vc_aug 106 takes x8; INTERNAL tier), lr 5e-5, 6000 steps. Resume G: same train10.sh call with `--ckpt_path runs/G/ckpts/stepN.ckpt` and base NONE.
- Snapshots: logs/snap_<RUN>.tsv (v6 raw, old 0.698 and recal 0.380 counts, whisper words); summary script scratch only. Stops: eval10 default stop target 0.12 s (0.35 s gave 0/4 on p t k g by v6; 0.12 s gives b t d ck above 0.6).

## 2026-12-15 15:00: HANDOVER SNAPSHOT (read this first when resuming)

Three separate jobs (owner's rule): 1 speaker model, 2 listener model, 3 Sound Out / Sound Garden app sounds. This repo is jobs 1 and 2.

### Done today
- **Models closed out at 11:00** and pushed to private HF `oyekamal/phonics-models` (listener tiny F and X1, speaker tiny r9, internal folder). Listener target 80% accept / 10% wrong NOT met (best 3 MB: about 50 / 10). Listener PAUSED.
- **Owner ear review of speaker r9b**: 29 sounds correct, 18 wrong (p, ck, g, w, qu, f, s, sh, quiet th, v, z, voiced th, zh, h, ng, l, r, air), robotic on 30. File `reviews/speaker_r9b_ear_review_2026-12-15.md`.
- **Checker test**: v6 verifier ranks well (AUC 0.83); recalibrated threshold 0.380 (provisional, fitted on the same 47 labels). espeak wav2vec2 useless on isolated sounds. `research/08-wav2vec2-phoneme.md`, `research/exp_w2v_espeak/`.
- **Research on small TTS training**: `research/09-small-tts-training.md`.
- **vc_aug** (voice conversion of ear-approved sounds into 6 VCTK voices): 618 conversions, owner reviewed 141 takes: 126 correct, 15 wrong. `round2/vc_aug/approved.jsonl` = 107 takes; 19 correct takes HELD because their source is a public reference clip with unverified licence (all f and zh, plus aw, ar, or, ear, ure). Release with `apply_review.py --allow web_unverified_licence` only after the licence is cleared. Review text `reviews/vc_aug_ear_review_2026-12-15.txt`. Weak in conversion: ng (4 of 6 wrong), l (3 of 6 wrong), m (wrong).
- **aug_safe** (mild pitch / tempo / gain / EQ / echo): 2,507 variants kept from 1,040 isolated clips (30 min). Owner ear check of the 61 strongest pairs: all correct. `round2/aug_safe/`, `reviews/aug_safe_ear_review_2026-12-15.md`. Use each row once; hold out by source clip.
- **Data count for speaker r10**: VCTK 16,092 utterances / 16.1 h / 109 speakers; isolated 1,040 unique clips / 13 min / 23 speakers / 46 sounds (NO clip of aw-au). Rarest: voiced th 2, p 3, ng 4, z 5, k 5.

### Running on spark at 15:00 (`ssh spark`, work only in `~/kamal/phonics-model`)
- **Speaker r10** `round2/speaker_r10/` (Piper-medium VITS, warm-started from Piper en_GB alba checkpoint; licence chain recorded in `DATA.md`, not verified at source by the lead):
  - Run **A**: VCTK + original isolated, 8000 steps, about step 4000 at 14:30. Machine scores (v6 at 0.380, of 47): step 1000 12-19, step 2000 28, step 3000 23-25. Same level as r9 so far. Words poor (2-5 of 20). p, ck, g, qu, h, zh, v near zero.
  - Run **G**: from A step 3500, adds aug_safe (2,507, once each) + vc_aug (106 takes x8). Internal tier. First checkpoint about 15:00.
  - Runs B (MRD) and C stopped at checkpoints to restore memory headroom.
  - Finding: isolated stops are much better at 0.12 s than 0.35 s (eval default now 0.12 s).
- **YouTube harvest round 2** `harvest/r2/` (scripts `harvest/r2_*.py`, NOT committed yet): 6,807 search hits, 400 videos picked, 67 audio files, 291 candidates in `manifest_r2.jsonl`, 218 in weak pool. Machine labels only. Report `harvest/REPORT-r2.md` and ear page not built yet.
- **VCTK cut-outs** `round2/vctk_cuts/` (started 14:25, CPU only): forced-align VCTK, cut isolated continuants and vowels (and aw-au), page for owner ear check at laptop `/tmp/claude-1000/s/305642130852/scratchpad/vctk-cuts/index.html`.

### Load rule on spark (owner, 2026-12-15)
Up to 4 runs of ours when the GPU is free; at most 2 (ideally 1) while another person's GPU job is on; keep 40 GB memory available; nice 10; checkpoints every 500 steps; never touch other people's processes. A teammate's `lp_lora_pilot` job was active all afternoon.

### To do next, in order
1. Speaker r10: score A4000/A5000 and G1000..G3000; compare A vs G on the 18 ear-wrong sounds (does the new data help); stop rule = two flat scores. Rebuild the listening page (human reference first, clean-licence voice, NOT the Alice voice, 18 wrong sounds first) at `/tmp/claude-1000/s/305642130852/scratchpad/spk-r10/index.html`; lead publishes it as a private artifact; owner listens.
2. Speaker r10: int8 export, size, real-time factor (fp32 export is 77 MB).
3. Harvest r2: finish, write `harvest/REPORT-r2.md`, build ear-sample page, commit scripts with explicit paths.
4. VCTK cut-outs: owner ear check on the sample page, then `metadata_cuts.csv` may join training.
5. Fold ear-cleared harvest and VCTK cuts into the next speaker fine-tune.
6. **Listener restarts after the speaker round** (owner agreed 2026-12-15): new isolated data (aug_safe, vc_aug correct AND wrong takes, harvest, VCTK cuts); train two versions, clean-licence only and everything, so the owner can see what the doubtful data is worth. Adult-voice only until a consent step for child recordings exists.
7. If the 8-10 weak sounds are still wrong: a short recording session with a few adults (owner's call, consent step needed).

### Open decisions (owner's)
- ElevenLabs-modelled voices (River, Alice): `iso_alice` is in the isolated set and all vc_aug takes derive from River clips, so A is public-tier only if cleared and G is internal either way.
- Licence of the 24 public reference clips (releases 19 held takes, incl. all f and zh).
- Listener training data licences (L2-ARCTIC, Hindi letters, early-literacy, GPL Kaggle set): F and X1 cannot ship until decided.
- GPL-derived sounds (ay, ow, oy, uh) in a store app; buzzy-but-correct vc takes (5) kept in for now.

### Private listening pages (owner only)
- Speaker r9 review: https://claude.ai/artifact/MqeZs2UhCiWkbqAmiaWzVf
- Sounds in more voices (vc_aug, reviewed): https://claude.ai/artifact/F5ay1m3yMFqBD7neiuPqtQ
- Safe audio changes (aug_safe, reviewed): https://claude.ai/artifact/Ss4Nhe5tfcduugE5b1sdMj

### Job 3 state (other repos, for reference)
Sound Out 1.2.0 (versionCode 6) built and signed, bundle at `~/Documents/free_work/sound-out-releases/SoundOut-v1.2.0-build6-2026-12-15.aab`; owner uploads to Play himself. Sound Garden live with the new sounds (PR #13, #14). Not done: new-voice SHORT blend clips (both apps still play old short clips on blend/read screens), ao / aa-r / f still old, Sound Garden hard-coded-date test, owner review of the 80-clip word sample (https://claude.ai/artifact/KWo3AbPXPMoeUpemWwiqCW), Sound Out repo is private so its web app is offline.

## 2026-12-15 15:30 — YouTube harvest round 2 (machine labels, not ear-checked)

Report: `harvest/REPORT-r2.md`. Result: 354 adult clips (round 1: 78), 42 of 47 sounds, 33 speaker ids; `cc` tier 65 clips from 24 videos (consonants and digraphs only); no sound reaches 20 clips from 8 speakers. Why round 1 failed: it labelled every speech burst by position or title and rejected 71% for words; no isolated-sound test, no captions, OCR on 2 videos. Round 2 keeps a clip only when 2+ different cue types agree (chapter/title, example word, written letters, chart order, on-screen letters) and v6 does not contradict. YouTube sign-in walls refused about 60% of fetches (96 of 400 picked videos downloaded). Ear page for Kamal: `/tmp/claude-1000/s/305642130852/scratchpad/yt-harvest2/index.html` (copy on spark `harvest/r2/page/index.html`). Data (audio, captions) only on spark `~/kamal/phonics-model/harvest/r2/`; git has manifests with ids and timestamps.

Resume (spark, `cd ~/kamal/phonics-model/harvest`, `PY=~/kamal/phonics-model/.venv-h/bin/python`, deno at `~/kamal/bin/deno`):
```
$PY r2_fetch.py pick                 # rank videos from r2/search.jsonl (skips ones already fetched)
$PY r2_fetch.py one                  # metadata + captions + audio, one stream, skips sign-in walls (run only when YouTube allows)
nice -n 10 $PY r2_cand.py --all-new  # cues + v6 per video -> r2/cands/ID.json (old videos: --all-old --redo)
$PY r2_ocr.py --min 6 ID ...         # optional on-screen letters, downloads 360p video, deletes it after
$PY r2_select.py && $PY r2_stats.py --json r2/stats_r2.json > r2/stats_r2.md
$PY r2_page.py r2/page/index.html    # ear page, then scp to the laptop
```
Next: Kamal's ear verdicts on the page decide which cue pairs and grade to trust; only the `cc` tier may go into a shipped model, and CC BY attribution needs the video id (in the manifest). One-cue pool with strong v6 (234 clips) is in `harvest/r2_pool_one_cue.jsonl`, not kept.
- 16:35 round 10 results (machine only): G plateau after step 3000 (recal count 31-34 of 47, round 9 on the same rule 27); A4000 vs G3000 on the 18 ear-wrong: mean verifier 0.365 -> 0.494, 8 -> 10 of 18 above 0.38 (11 with G4000). Still failing: g, f, qu, ng, voiced and quiet th. Stops 0.12 s and per-sound duration/noise settings found at inference. Baked-speaker int8 of G3000: 18.8 MB, RTF 0.042 spark / 0.51 laptop. Details: round2/speaker_r10/RESULTS.md. Run J (G3000 + 216 harvest clips, INTERNAL) running on spark; B, C, H stopped early (memory rule); checkpoints kept in spark round2/speaker_r10/runs/*/ckpts. Listening page: /tmp/claude-1000/s/305642130852/scratchpad/spk-r10/index.html (G3000 and A4000 in VCTK voice p225, tuned stop/noise settings).
- Resume J: `cd ~/kamal/phonics-model/round2/speaker_r10; setsid nohup nice -n 10 bash scripts/train10.sh J $PWD/data/mix/metadata_J.csv NONE 5000 32 5e-5 5e-5 --data.num_workers 6 --ckpt_path $PWD/runs/J/ckpts/stepN.ckpt > logs/train_J.log 2>&1 < /dev/null &` ; snapshot watcher `bash scripts/snap10.sh J 5000`.

## 2026-12-15 17:00 RESUME HERE: round 10 overnight queue on spark (deadline 2026-12-16 11:00 PKT, laptop not needed)
- Queue: `~/kamal/phonics-model/round2/speaker_r10/scripts/queue_overnight.py`, pid 1964512 (setsid nohup nice 10), log `round2/speaker_r10/logs/queue_overnight.log` (a tick line every 2 min), state `queue_state.json`. Restart if dead: `cd ~/kamal/phonics-model/round2/speaker_r10; setsid nohup nice -n 10 python3 scripts/queue_overnight.py >> logs/queue_overnight.log 2>&1 < /dev/null &`.
- Stages: J continues (to step 3000, then stopped as flat by the rule); the big mix K is built (`scripts/build_K10.py`: J rows + 399 mild augmentations of the new real clips with aug_safe/augment.py (same limits, imported read-only) + VCTK cuts with their own flag 249 `cut`, max 25% of isolated rows, only when `round2/vctk_cuts/metadata_cuts_approved.csv` exists; the queue waits up to 90 min for it, never uses metadata_cuts.csv; per-sound floor 40 rows); then main chain K (12000 steps lr 5e-5) -> KB (6000, 2e-5) -> KC (6000, 1e-5) -> KD (6000, 5e-6), each from the best-scored checkpoint; variants L (K + MRD), M (K without cuts), N (K, lr 1e-4) when capacity allows. A snapshot watcher scores every 1000 steps (v6 recal 0.380 + old 0.698 count + Whisper words) into `logs/snap_<RUN>.tsv`, `res/`.
- Watchdog every 2 min: available memory < 40 GB or another person's GPU job > 8 GB -> one run (newest stops, checkpoint kept, resumes later); 2 runs when foreign GPU 1.5-8 GB or memory 40-50 GB; 3-4 runs when the GPU is free and memory >= 60 GB. Other users' processes are never touched. Disk < 150 GB free: prune non-best intermediate checkpoints of stopped runs.
- At the deadline: stops runs, renders `res/final_page_wavs/<run><step>/` (47 sounds + 20 words, VCTK voice p225, stops 0.12 s, per-sound settings), writes `OVERNIGHT_STATUS.md` and `hf_ready/` (fp32 onnx + config json, baked-speaker int8, MODEL_CARD.md marked INTERNAL, sizes.txt).
- **STILL OWED (laptop, token never on spark):** push `round2/speaker_r10/hf_ready/` to the private repo `oyekamal/phonics-models` under `internal/speaker_r10/` (token over ssh stdin, never stored on spark), as in round 9's upload. Then rebuild the listening page from the best checkpoints (`scripts/build_page10.py`).
- Run J: from G step 3000, G data + 216 harvest clips (INTERNAL). Runs A, B, C, G, H stopped for the reasons in DECISIONS.tsv (A: flat; B, C, H: memory rule; G: flat).

## 2026-12-15 17:05: lead's note for tomorrow's session (owner away until about 11:00 on 2026-12-16)

Owner's instruction (2026-12-15 evening): keep training until 2026-12-16 11:00 PKT at maximum safe spark power, add all ear-reviewed sets without asking again, then push the model to Hugging Face.

Running detached on spark (verified PPID 1, no tty, deadline epoch 1797400800 = 11:00 PKT):
- `round2/speaker_r10/scripts/queue_overnight.py` (log `logs/queue_overnight.log`): J, then K chain and variants, watchdog 1 to 4 runs.
- `round2/vctk_cuts/scripts/run_approved.sh`: writes `metadata_cuts_approved.csv` (queue polls 90 min for it).

Ear reviews applied today: vc_aug (107 approved), aug_safe (all 61 pairs correct, 2,507 variants), harvest r2 (109 correct / 20 wrong / 1 noisy of 130; `harvest/r2_approved.jsonl` 216 clips, rule: v6 top-1 agrees with the two-cue label = 77/81 by ear), VCTK cuts (46 correct / 5 wrong of 51 marked; w excluded; owner: "correct but very short").

FIRST THINGS TOMORROW, in order:
1. `ssh spark`, read `round2/speaker_r10/OVERNIGHT_STATUS.md` and the queue log; check nothing of ours is still running after 11:00.
2. Push `round2/speaker_r10/hf_ready/` to private HF `oyekamal/phonics-models` under `internal/speaker_r10/` from the laptop (token over stdin, never stored on spark; confirm the repo is still private before and after). OWED to the owner.
3. Build the final listening page from `res/final_page_wavs/` (human reference first, best overnight checkpoint, G3000, round 9; 18 ear-wrong sounds first; verdict + comment + copy-as-text), publish as a private artifact, send the link.
4. Machine scores so far (v6 at 0.380, of 47): r9 27; A4000 about 25-28; G3000 34/31; J1000 34/31; J2000 33/28. On the 18 ear-wrong sounds G beat A (mean 0.365 -> 0.494; 8 -> 10-11 pass). Still failing everywhere: g, f, qu, ng, quiet th, voiced th. Nobody has listened to round 10.
5. Then the listener restart (see the 15:00 snapshot, step 6), and the remaining ~300 harvest videos only if the owner agrees (YouTube refused 60% of fetches).

Private pages: early round 10 page (G3000 vs A4000 vs r9) https://claude.ai/artifact/HCxypqe8hfunBtzjSMAcTC ; VCTK cuts https://claude.ai/artifact/Qc9RozTUL7DKMAVWNDDoyC ; harvest r2 page is LOCAL only (`~/Documents/free_work/phonics-review-pages/youtube-harvest-r2.html`, standard-licence audio is never uploaded).

### Round 10 loop state (2026-12-15 ~17:30 PKT)
- Spark unreachable from the laptop since ~16:57 (ssh timeout, tailscale ping no reply). Queue pid 1964512 (detached, deadline 11:00 PKT 12-16) not verified since. Do not guess its state; first action on reconnect: `ps -p 1964512; tail logs/queue_overnight.log`.
- Best checkpoint so far by machine score: G3000 (34/31) and J1000 (34/31); Kamal's ear says not good, so machine scores are not trusted.
- Critic written, NOT yet run: round2/speaker_r10/scripts/critic10.py (v6 + acoustic ratios + fault flags + UTMOS if loadable; prints the single biggest gap). Run on spark: `.venv-a/bin/python scripts/critic10.py res/<snap>_iso_v03 <repo>/round2/speaker_r9/page_r9b/ref TAG` after score10.sh.
- Next: (1) decoder test: ref wavs -> enc_q -> dec, score with critic10 (if degraded the decoder is the bottleneck); (2) run critic on G3000/J1000/K snapshots on iso_v03; (3) one targeted change for the biggest gap, one DECISIONS.tsv row per round.

### RESUME HERE after the 12-15 17:56 spark reboot (updated 20:17 PKT)
- Spark rebooted 16:58-17:56; all runs died. Crash damage: only logs/queue_overnight.log had null bytes (harmless); queue_state.json was gone; ckpts G3000/G4000/J2000 load fine; snap tsvs clean.
- queue_overnight.py fixed (start from nothing, state atomic, corrupt state = fresh): builds no-cuts data at once, runs M/P/Q (no cuts) immediately, rebuilds with cuts when metadata_cuts_approved.csv lands. build_K10.py bug fixed: cuts wavs live in vctk_cuts/wavs_approved (were 0 cut rows; now 3334, flag 249).
- Relaunched 20:09 (pid 877113). Running at 20:17: K (cuts, 12000), L (cuts+MRD), M, P (no cuts); Q killed by the watchdog at mem 54 GB (relaunches when allowed). GPU 96%, steps ~0.3-0.4 it/s per run.
- Reboot-proof: user crontab `@reboot sleep 90 && ... queue_overnight.py` installed (crontab works without sudo). Runs resume from their last ckpt by themselves.
- Critic (scripts/critic10.py) not yet run; decoder test not yet done.

### Loop state 20:55 PKT (round 1)
- Running on spark: K (cuts, 12000), R (K + fricative rows x3, 8000), L (cuts+MRD), M (no cuts). Critic table per snapshot: `bash scripts/crit.sh res/<RUN><STEP>_iso_v03 TAG` -> res/critic_TAG.tsv. Best machine so far still G3000 / J1000 (34/31); K1000 30/28. UTMOS ratio r9 0.75, G3000 0.89, J2000 0.95, K1000 0.94. Decoder is not the bottleneck (reconstruction 39/47 vs 31/47 text-generated).
- Next: critic each 1000-step snapshot of K and R, compare R vs K at equal steps; next change per the gap named. Do not restart queue with pkill -f / grep patterns that match my own ssh command (killed it once; restarted).

### Loop state 21:45 PKT
- K at 4000, R at 1000, L at 500 (relaunched after flapping). critdog.sh (spark, detached) writes logs/critic_log.txt for each new iso_v03 snapshot; queue restart script scripts/restartq.sh (kills by awk on args, never pkill -f). Compare R vs K at equal steps; critic gap so far: voiced fricatives (zh, th-voiced, v), v6 ~0, vowels flagged robotic everywhere (flag not discriminative).

### Loop state 23:40 PKT
- K at 9500 (plateau on v6, UTMOS ratio 0.98 at K9000). Foreign GPU job 25.6 GB present, queue allows 1 run. R stopped at 1000, L 500, M 0; they resume from ckpt when allowed. Best by machine still G3000/J1000/K8000 (33). Next: KB..KD chain after K12000, critic on each; finalize at 11:00 writes hf_ready.

### Loop state 23:50 PKT (lead plan: text-side fixes)
- S running (dedicated symbols, base runs/S/base_K8000_sym.ckpt, csv data/mix/metadata_S.csv); S2 (metadata_S2.csv: voiced-fricative cuts as isolated + drop bad originals) queued next. K stopped at 9500 (resumable). Scripts: build_S10.py, build_S2.py, trainchk.py, killrun.sh. After S3000 critic vs K3000: kill S via scripts/killrun.sh S and let S2 run.

### Loop state 00:50 PKT
- S flat vs K at 3000 (31/31). S stopped (ckpts kept in runs/S). S2 launching from base_K8000_sym.ckpt (csv metadata_S2.csv). Compare S2 1000..3000 vs K/S, especially v / th-voiced / zh rows in res/critic_S2xxxx.tsv.

### Loop state 02:10 PKT
- foreign GPU job gone; running KB (chain, from K), R, S2 (to 8000), T (prior-only, from S2 3000). Scores so far all in one noisy band (iso_v03 26-33/47). Check logs/snap_T.tsv and logs/critic_log.txt. Patched ext/piper1-gpl lightning.py (PRIOR_ONLY env) only affects run T (train10.sh sets it).

### Loop state 02:30 PKT (ruler)
- Use scripts/ruler.sh EXPORT TAG (564 clips) results in logs/ruler.txt; noise floor 0.02 mean v6 / 1-3 sounds. Best per step: R (fricative rows x3 on K data, from G3000). K plateau 0.50-0.52. Running: R (resumed at 1500), T (prior-only), KB killed, S2 stopped. rulerdog.sh scores new R/T/L/M exports.

### Loop state 03:00 PKT
- Ruler table: all variants 0.51-0.53 (equal within noise 0.03). Ceilings: human refs 0.819, enc_q+dec reconstruction 0.65-0.67. Running R (to 8000), T (prior-only), U (decoder-only from R3000). Finalize picks top 3 by ruler mean (logs/ruler.txt). Patched lightning.py has PRIOR_ONLY (run T) and DEC_ONLY (run U) switches; copy in round2/speaker_r10/lightning_prior_only.py.txt.

### Loop state 04:00 PKT
- Plateau: every variant 0.51-0.53 mean v6 (human refs 0.82, enc_q+dec 0.65-0.67). T discarded (0.47-0.48). Running R, U, L (MRD), M. Next: compare L/M/U at 3000-4000 vs R; finalize 11:00 ranks by logs/ruler.txt.

### Loop state 04:20 PKT (single voice plan)
- Per-voice table logs/voices_VR5000.txt. Running V1 (p228), V2 (iso_v03), V3 (harv_0) from R5000 + U + L; vdog.sh writes logs/vdog.txt (own-voice ruler per export). Step 3 (per-sound baked settings, second checker = tiny listener v7 5mb in round2/listener_v7/export, scorer.py TinyListener) after the best voice is known.

### Loop state 05:30 PKT
- Voice specialisation: no gain, stopped. Baked single-voice table R5000/vctk_p228 (scripts/bake.sh; res/bake/R5000_p228/best): tiny v7 27 correct/17 not_sure/3 wrong vs human 29/16/2, round 9 18/20/9; UTMOS ratio 1.00. logs/best_bake.txt names the table finalize ships in hf_ready/single_voice. Running: U, L; baking U2000/p228 and R5000/iso_v03.

## 2026-12-16 09:45: lead resumed (builder agent stopped: model weekly limit, resets 2026-12-17 09:00)
- Queue alive (L, P, Q training; deadline 11:00 PKT). Spark has not rebooted since 17:56.
- Bake results, tiny v7 listener (correct / not sure / wrong), voice p228: R5000 best-of 27/17/3; R5000 with fixed-noise export (reproducible per sound from stored noise) 25/18/4; U2000 24/19/4; R5000 on iso_v03 23/17/7. Human refs 29/16/2, round 9 18/20/9.
- Honest on-demand number (median10.py, 8 random draw sets with baked settings): 17-23 correct, 4-7 wrong per set; median-by-v6 set 23/19/5.
- Listening page built from R5000fix_p228 best clips + 10 plain words (R5000, p228) with build_page10b.py (fixed two script hooks on removed buttons); published privately: https://claude.ai/artifact/7jt3x1ndUTyqxTVUwdRDkk
- Next: 11:00 finalize -> pull hf_ready/ to the laptop, add the fixed-noise model + R5000fix_p228 clips + best.json, push to private HF oyekamal/phonics-models internal/speaker_r10/ (token from the laptop only).

## 2026-12-16 10:40: RESUME HERE: queue runs to 2026-12-17 11:00, new run W (held sounds)
- Kamal: "dont stop the training". Queue DEADLINE moved to 2026-12-17 11:00 PKT (line 6 of scripts/queue_overnight.py; backup .bak1216). Finalize + hf_ready now happens then, not 12-16.
- Kamal's ear review of r10 page (reviews/speaker_r10_ear_review_2026-12-16.txt): 36/46 correct (r9 14/29); main fault: m, n, sh end with an added "a"; wrong: qu, th-quiet, ng, l, y, short-o, schwa, r-ure.
- Held-sound set (scripts/hold10.py, .venv-a): approved VCTK cut-outs of holdable sounds, edges trimmed 15%, lengthened to 0.40-0.60 s, fades. Methods pv512 / pv2048 / tile (pitch-period loop). v6 pass (top1 right and ver>=0.38) vs the unstretched cut: hiss sounds keep it (sh 138->144, s 144->130, f 120->114, z 120->107); voiced sounds lose half or more (m 139->74/97 best-of-methods, n 106->76, ng 123->46, l 43->35).
- Kept only checker-passed, one per source cut: 968 clips (data/mix/hold_passed.csv, symlinks h_* in data/mix/wavs, flag 250). metadata_W.csv = metadata_K_fric.csv + these (29,996 rows).
- Run W launched 10:38 from runs/R/ckpts/step5000.ckpt, lr 5e-5, to step 8000. Judge it on the ruler AND on the added-vowel fault for m/n/sh (critic10 late_voiced / tail), not v6 alone.
- Trap hit: `pkill -f queue_overnight.py` inside `ssh '...'` killed the ssh shell itself (pattern matched its own command line). Use `ps -eo pid,cmd | grep "[q]ueue_overnight"` and kill by pid.
- Still owed: HF push of the R5000 fixed-noise model + best takes (from the laptop, private repo).

## 2026-12-16 11:40: gauntlet loop running (Kamal: "dont stop until i said so")
- Queue DEADLINE now 2027-01-31 (effectively no stop). L finished 8000; ruler L1000-L7000 0.514-0.535, same plateau as every variant (R8000 0.535, U6000 0.538). Training variants do not move the ruler.
- Critic gap found: critic10 never flags m/n (nasals not checked for added vowel) and missed sh; v6 gives m 0.93, n 0.95 while Kamal hears "ma"/"na". Energy test (scripts/tailvowel10.py) also fails (ref m scores more vowel-like than ours). Dropped.
- New independent critic scripts/phonrec10.py: greedy CTC phones from wav2vec2-lv-60-espeak (not used in training or v6). R5000fix best: m "n aː", n "n aː", sh "ʃ a h", v "v a r", y "j a", l "dʒ a"; refs: n "n", sh "ʃ", v "v", m (nothing). Matches Kamal's ear. Table: round2/speaker_r10/phonrec_R5000fix_vs_ref.txt.
- Next: phone-critic all 60 candidate takes per consonant (logs/phonrec_cands.log, res/bake/R5000fix_p228/phonrec.tsv), pick takes with no vowel phone, then best v6; if none, trim the tail at the CTC vowel onset.
- 12:00 ROOT CAUSE of "ma"/"na"/"sha": phone critic on all 60 baked takes per consonant: 0 vowel-free takes for m, n, sh, l, r, v, y, w, zh, th (scripts/pickclean10.py; only s, z, h have clean takes). Then phone critic on the TRAINING clips (res/diag_iso): original iso clips carry the vowel (m "m aː", n "n aː", sh "ʃ ɑ", s "s ɑ", l "l aː", v "a v a"); harvest + vc_aug mostly clean (sh "ʃ", s "s"). aug copies inherit it. The model learned the vowel from iso data.
- Fix (one change): scripts/cleanvow10.py cuts iso_/aug_ consonant clips 10 ms before the CTC vowel onset, 30 ms fade, keeps only if the re-check hears the consonant and no vowel (map in data/mix/cleanvow/map.tsv). Next: metadata_X = K_fric with those rows swapped/dropped, run X from R5000, judge with phonrec10 on new bakes (vowel-free takes for m/n/sh) + ruler.
- 12:00 cleanvow10 result (map: data/mix/cleanvow/map.tsv): keep 99, cut 153, drop 1231. The phone model often does not name an isolated consonant at all, so "drop" is not proof of a bad clip; applied ONLY to Kamal's ear-faulted m, n, sh, l, y (r, v, z, f, s, th he heard correct: untouched). metadata_X.csv = metadata_W.csv with those iso/aug rows: cut 145 swapped to cv_*, 933 vowel rows dropped, 99 clean kept (29,063 rows). Run X launched 11:59 from R5000, lr 5e-5, to 8000.
- Gauntlet vowel metric: scripts/vowtest10.sh TAG (eval10 plain takes, voices p228/p236/p232, phonrec10 on 17 consonants) -> logs/vowtest.txt. Baseline R_5000: vowel heard 44/51, m/n/sh/l/y 14/15. A run passes this gate only if m/n/sh/l/y drops clearly (<=7/15) without the ruler falling beyond noise.
- 12:45 X_1000 vowtest: vowel heard 42/51, m/n/sh/l/y 11/15 (sh 2->0, n 3->2, m/l/y still 3/3). Baseline 14/15; W_3000 14/15. Ruler for X1000 pending. Gate (<=7/15) not yet met; waiting X_2000/X_3000.
- 13:30 X_2000 vowtest: vowel heard 41/51, m/n/sh/l/y 13/15 (worse than X_1000 11/15). Ruler (run by hand, rulerdog does not cover X): X1000 0.541, X2000 0.543 (baseline R5000 ~0.53, ok).
- 13:30 Diagnosis of remaining "alone" (flag 250) rows for m/n/sh/l/y in metadata_X (phonrec10 on 451 clips, res/x2diag): vowel heard in h_ held clips m 48/97, n 41/76, l 26/35 (sh 12/144, mostly hiss/empty), harv m 5/11, n 6/15, y 8/9, l 1/1; cv_/aug/iso are clean. So the held-sound set (run W's lengthened VCTK cuts) re-teaches the vowel for m/n/l and harv for y. metadata_X2.csv = metadata_X minus the 153 h_/harv_/vcaug_ files (215 rows) where phonrec hears a vowel for m/n/sh/l/y (28,848 rows). Will queue as X2 if X_3000 is still >=12/15.
- 13:40 X_3000: vowel heard 41/51, m/n/sh/l/y 11/15 (sh 0, n 2, m/l/y 3 each); ruler X3000 0.533. Gate (<=7/15) NOT met at 1000/2000/3000 (11, 13, 11). Gain is only sh (hiss), the held m/n/l clips + harv y still carry the vowel.
- 13:40 Launched X2 (queue restarted by pid, new pid 3692202; queue_overnight.py edited: BASES/VARS/want.insert like X; backup scripts/queue_overnight.py.bakX2). X2 = metadata_X2.csv from R5000, lr 5e-5, to 8000; it starts when a slot frees (3 running, W at 7000). X keeps running.
- 14:10 X_4000: vowel heard 39/51, m/n/sh/l/y 12/15 (sh 0; m,l,y 3, n 3); ruler X4000 0.543. Still fails gate. X2 started training 14:04 (xwatch.sh on spark tests every new X_/X2_ export + ruler).
- 14:15 Per Kamal/lead (14:10): single training run only. Q stopped at 5000, X stopped at 4000 (final X: 1000 11/15, 2000 13/15, 3000 11/15, 4000 12/15; ruler 0.541/0.543/0.533/0.543, gate failed). Only X2 trains now; I run only vowtest10 + ruler (xwatch.sh, niced) per X2 export, no other launches.
- 14:10 Kamal: run ONLY ONE model on spark (other developers need it), overnight. Chosen: X2 (R5000 base, vowel-clean m/n/sh/l/y data; the targeted fix for Kamal's "ma/na/sha"). queue_overnight.py: want filtered to ["X2"], allowed=1 (backup scripts/queue_overnight.py.bakSingle). Stopped by the queue: Q at ckpt step5000, X at ckpt step4000 (runs/Q, runs/X kept; exports up to X_3000/Q). W finished 8000 (no vowel gain). To go back to several runs: restore .bakSingle and restart the queue by pid.
- 14:30 X2_1000: vowel heard 43/51, m/n/sh/l/y 11/15 (m 2, n 3, l 3, y 3, sh 0); ruler 0.551. Not passing yet.
- 14:50 X2_2000: 11/15 (vowel 42/51), ruler 0.544. X2_3000: vowel heard 40/51, m/n/sh/l/y 9/15 (m 1, n 2, sh 0, l 3, y 3), ruler 0.569. Improving, gate (<=7) not yet met.
- 15:00 X2_4000: vowel heard 41/51, m/n/sh/l/y 11/15 (m 3, n 2, l 3, y 3, sh 0), ruler 0.554. Noisy; 3000 was 9/15.
- 15:20 X2_5000: vowel 38/51, m/n/sh/l/y 9/15 (m1 n2 sh0 l3 y3), ruler 0.553. X2_6000: vowel 36/51, 10/15 (m2 n2 sh0 l3 y3), ruler 0.559. l and y are 3/3 at every step in every run: their vowel is not from the clips examined (h_/harv/vcaug/cv/aug/iso); needs a separate look (model-side or other sources).
- 12-17 09:55 X2 finished. X2_7000: vowel 37/51, m/n/sh/l/y 9/15 (m2 n1 sh0 l3 y3), ruler 0.560. X2_8000: vowel 34/51, 9/15 (m2 n1 sh0 l3 y3), ruler 0.566. Gate (<=7/15) NOT met at any step; best 9/15 (X2_3000, 5000, 7000, 8000). Gains: sh fixed, n/m partly, whole-vowel count 44->34/51, ruler up 0.53->0.57. l and y remain 3/3.
- 2026-12-17 09:55: X2 finished 8000 at ~15:30 on 12-16; the single-run queue had nothing after it, so spark trained NOTHING overnight (lead's mistake; Kamal had asked for overnight training). Fix: X2 target raised to 30000 (VARS + want, backup scripts/queue_overnight.py.bak1217), queue restarted by pid; it resumes X2 from its last ckpt as soon as memory allows (another developer's job holds 91.5 GB GPU memory, 22 GB free < 40 GB rule). Bake of X2_8000 (fixed noise, p228) + phone-critic pick running on CPU: scripts/bakeX2.sh -> logs/bakeX2.log.
- Lesson: in single-run mode always give the one run a long target (or a follow-on) so the GPU never idles overnight.

## 2026-12-17 listener v9
- 10:10 Data built on spark (`round2/listener_v9/`, CPU, nice 10): new adult positives clean list 4,631 (VCTK cuts 4,406 CC BY 4.0; aug_safe from Chaski train speakers 225 CC BY 4.0, of which 33 cut and 2 kept by map.tsv, 126 dropped as vowel-carrying), all list 5,862 (clean + aug_safe polyu real 102 and converted voices 807, harvest r2 216 [cc 36, research 180], vc_aug approved 106); new negatives 9 (owner-rated WRONG vc_aug takes from Sound Out sources). 1,247 of 2,507 aug_safe variants DROPPED: their source speakers are val/test speakers of the listener (the iso set contains voice conversions of val speakers wh_g001/n002/w00x); leak check also by waveform match (ncc >= 0.8) against val/T1c/Chaski-test/ear clips. Registry m/n/sh/l/y training clips that are map-judged iso clips: 36 replaced by cut version, 89 dropped, 1 kept. Clean list also drops ReadingCraft, teacher clips, web arms r2/r3, web_polyu base, phoneme collection, Hindi letter names, L2-ARCTIC, early-literacy; keeps Hillenbrand, Chaski, NNCES (CC0), so762, Common Phone. Stats `round2/listener_v9/v9_stats.json`; scripts `round2/listener_v9/scripts/` (match9, build9, ds9, train_tiny9, queue9).
- 10:12 Queue `scripts/queue9.py` started on spark (waits for available memory >= 46 GB, 24-25 GB now; teammate job holds ~90 GB): v9all (init X1, 6000 steps, lr 6e-4) then v9clean (from scratch, 10000 steps, lr 2e-3), sizes 3 MB and 5 MB.
- 2026-12-17 10:25 X2_8000 bake (fixed noise, p228; res/bake/X2_8000fix_p228): v6-picked best: v7 28 correct / 15 not sure / 4 wrong (R5000fix 25/18/4, human refs 29/16/2). Phone-critic pick (pickclean10 -> best_clean/, best_clean.json): vowel-free clean takes now exist for m (13 of 60), n (5), sh (12), s, f, v, z; still none for l, y, ng, r, w, h, zh, both th, qu. best_clean: v7 27/16/4; phones m "n m", n "n", sh "ʃ" (R5000 had "n aː", "n aː", "ʃ a h"); l "ʉ l ʌ", y "l j aː", ng wrong. => Kamal's m/n/sh fault fixed by machine; l, y, ng remain.
- 10:20 spark memory freed (other job ended): X2 resumed from 8000 toward 30000 (~6k steps/h alone, so ~14:00 at 30000 if alone); listener v9 queue started too.
- 10:50 Correction: v9all did not keep running. The queue guard killed it at step 0 (10:26, one reading of 26 GB available while a teammate job held 62 GB); no checkpoint existed yet, so the restart begins at step 0. Guard changed: no check in the first 5 min, then kill only if the max of 3 consecutive minute readings is below 40 GB. Queue restarted (waiting for memory, 35 GB).
- 2026-12-17 11:00 phonics-lab app (private Orenda-Project/phonics-lab) now serves X2_8000 fixed-noise + best_clean takes (hf_upload/speaker_x2, gitignored); e2e: all 47 live generations match stored takes (max diff 5e-5). Listener in app still v7 tiny F until v9 passes.
- 2026-12-17 11:25 X2 past 8000 REGRESSES on the vowel gate: X2_9000 35/51 (10/15), 10000 39/51 (10/15), 11000 41/51 (11/15); ruler flat 0.548-0.562. X2_8000 stays the best speaker (in the app). Speaker queue paused (want=[], allowed=0; restore scripts/queue_overnight.py.bakX2run to resume); X2 stopped at ckpt 11000. GPU handed to listener v9 (54 GB available after X2 stopped; the other developer holds 62 GB).
- 11:56 Order change: queue9 now runs only v9all, then logs `gpu_free`, then exports (3/5 MB ONNX to round2/listener_v9/export/v9all) and evaluates on CPU, then stops. v9clean stays defined in queue9.py (start later with V9_STAGES=v9clean) and nothing was deleted. The v9all run (pid 1175569, started 11:31, step 1500 of 6000 at 11:56, 0.91 s/step) was kept; a new queue process adopts it and waits for it to end. Expected end about 13:05 PKT. Note: the adopted run has no memory guard now (checked by hand).

## 2026-12-17 12:15 speaker Y (Kamal: improve and train, do not pause)
- Step 1 (CPU, X2_8000, flag 249 instead of 250 at inference; vowtest10 with FLAG=249 LABEL=X2_8000F249, eval10.py now reads FLAG): flag 249 does NOT remove the vowel, it is worse: vowel heard 41/51 (250: 34/51), m/n/sh/l/y 11/15 (250: 9/15; l 3, y 3 unchanged, m 3 vs 2, n 2 vs 1). So not an inference fix; keep flag 250.
- Data count check of metadata_X2 (flag-250 rows): l has only 44, y 6, m 84, n 99 rows, while flag-249 VCTK cuts have l 115, y 101, m 102, n 117. "alone" for l/y is almost unseen, so the model has little vowel-free 250 data there.
- Y data: scripts/cleanvow_all10.py (4 shards, CPU, nice 10) phone-checks every flag-250 row of all 18 consonants (f h l m n r s v w y z ng sh th-q th-v zh qu x; stops left alone) plus the flag-249 cut-outs; scripts/build_Y10.py writes metadata_Y.csv (drop/cut the vowel rows, add clean cut-outs again as flag 250, cp_ files).
- Queue: scripts/queue_overnight.py edited (backup .bak1217Y): pause line replaced by want=["Y"] only, base X2_8000, lr 2e-5, target 60000, and it waits while the listener's train_tiny9.py is alive. xwatch_Y.sh = xwatch.sh plus Y_ exports.
- 12:37 Y data built: metadata_Y.csv 26,491 rows (X2 28,848). 250-rows of 18 consonants: kept 2,875, cut to vowel-free 395, dropped 3,049; flag-249 cut-outs phone-checked: clean 340, no-consonant-named 387, vowel heard 789 (the VCTK cuts for l, y, n, m, v are NOT mostly clean: l 100/115 dirty, y 77/101); 692 cut-outs re-added as flag 250 (f79 h80 l15 m40 n32 r51 s72 v47 y24 z16 ng34 sh70 thq19 thv66 zh47). Thin 250 data after Y: l 59, y 30, w 30, qu 53 (w, qu have no 249 cuts). Per-sound counts: round2/speaker_r10/logs_buildY.txt.
- 12:37 queue restarted (pid 731241) with Y; it logs "waiting: listener train_tiny9 still running" and will launch Y (X2_8000 warm start, lr 2e-5, to 60000) when v9all ends. xwatch_Y.sh running (vowtest + ruler per Y export).
- 2026-12-17 13:05 Kamal approved running speaker Y alongside listener v9all (84 GB free); one-at-a-time rule relaxed for this pair.
- 13:03 Kamal approved running the speaker alongside the listener. Removed the "wait for train_tiny9" line from queue_overnight.py (backup .bak1217Y2), queue restarted by pid (812509), 40 GB memory guard kept, listener untouched. Y LAUNCHED 13:03:53: base X2_8000, metadata_Y.csv (26,491 rows), lr 2e-5, target 60000. Log shows the counter moving (13:11: epoch 0 batch 61/819, 0.19 it/s while sharing the GPU with the listener and a teammate job; X2 alone was 0.37 it/s; steps = 2 x batches). Expect ckpt 500 about 13:25, ~1.4k steps/h shared, ~4.4k/h alone; 60000 is about 14 to 40 h, so no idle night. xwatch_Y.sh will vowtest + ruler each 1000.
- 2026-12-17 14:08 Y_1000 (lr 2e-5, metadata_Y): vowel heard 31/51 (X2_8000 34), m/n/sh/l/y 9/15 (same), ruler 0.570 (X2_8000 0.566, within noise). Small gain; l y w ng r th zh still 3/3. Listener v9all trained to 6000 but its export failed (missing export_tiny7.py), so eval_done was false; listener agent fixing.
- 14:10 v9all trained 6000 steps (init X1, all list), finished 13:55 (GPU free then; queue logged a false eval_done because it called export_tiny7.py from the wrong directory). Export fixed by hand: `../listener_v7/scripts/export_tiny7.py runs/v9all export/v9all`, outputs checked: round2/listener_v9/export/v9all/listener_v7_tiny_3mb.onnx (3,011,070 bytes), listener_v7_tiny_5mb.onnx (4,801,926 bytes), parity 1e-6. Eval on CPU, same test sets as F/X1 (calibrated M3, accepted/wrong %): 3 MB T1c 47/6, phone-sim 38/6, Chaski LOSO 46/17, NNCES children 38/6, top-1 T1c 53; 5 MB T1c 54/7, phone-sim 47/8, Chaski 48/18, children 46/9. F 3 MB 49/7, 36/8, 40/15, 40/8; X1 3 MB 57/9, 47/9, 49/18, 49/10. Verdict: new adult data did NOT lift accept (3 MB below X1 on every set; wrong-accept lower on clean/children; Chaski still over 10%). Ear set (3 MB): 59% of correct accepted, 11% of wrong. v9clean not run (GPU handed to speaker Y).
- 2026-12-17 14:46 Y_2000: vowel 38/51, 11/15 (worse than Y_1000 31/9), ruler 0.591 (up 0.021, about noise). l y w ng r th-q zh 3/3 at every ckpt = data gap. Next: trim the vowel off flag-249 cut-outs with CTC timing (metadata_Y2), and a 3-draw vowtest to reduce noise. Y keeps training.
- 13:50 Y2 trim attempt (coordinator): scripts/trim_cuts10.py cuts flag-249 VCTK cut-outs of l, y, ng, r, w, zh, th-q, th-v (377 phonrec-dirty ones) 20 ms before the CTC vowel onset, 10 ms fade, rechecks. Result: only 3 keepers (r 2, ng 1, all "hears nothing"), metadata_Y2.csv = Y + 3 = 26,494 rows. Reason: the phone model hears the vowel at the START of most of these clips (no non-vowel part before it: l 82/100, y 41/77, ng 71/75, th-v 33/47, r 27/59), so there is nothing to trim to; short remainders (<80 ms) drop 17 l, 35 y, 21 r, 12 th-v. The vowel in VCTK l/y/ng cut-outs is a recogniser reading of a glide/nasal onset or a real leading vowel, not a trailing one. Counts per sound: logs_trimY2.tsv. Not worth a run; the data gap for l, y, w, ng, r, th, zh needs new sources (e.g. VCTK cuts with a wider consonant window, or held/pitch-tiled versions that phonrec accepts).
- vowtest10.sh: DRAWS=3 gives noise seeds 0/1/2 per voice (153 takes; eval10 reads SEED). 3-draw: X2_8000x3 112/153, m/n/sh/l/y 30/45; Y_1000x3 99/153, 25/45; Y_2000x3 110/153, 35/45 (single-draw 31/51 9/15 and 38/51 11/15). Single draws are noisy; Y_1000 looks best on the fair test.
- 14:05 coordinator round: (1) bakeY1000.sh (= bakeX2.sh for Y_1000, tag Y_1000fix_p228) running on CPU, nice 10. (2) xwatch_Y.sh restarted (pid 187790): every new Y_ export also gets DRAWS=3 vowtest (line "<tag>x3"). (3) Y3 DRAFT, not started: scripts/build_Y3_10.py -> data/mix/metadata_Y3.csv = Y + 2 extra copies (d1_/d2_ symlinks) of the 3,962 phone-checked flag-250 consonant clips (34,415 rows; l 59->177, y 30->90, w 30->90, m 124->372, n 131->393); queue_overnight.py has Y3 in BASES (Y_1000 ckpt) and VARS (lr 1e-5, 60000) but NOT in want. Start only if Y_4000 3-draw is still worse than Y_1000: stop Y first (one run at a time), then put Y3 in want.
- 15:05 Overnight plan (demo day 12-18): queue9 restarted, it adopts the running v9clean (pid 1467170, guard kept), then on its end runs export + eval with real file checks (3/5 MB ONNX and calib json must exist, else `eval_FAILED_missing`), then `scripts/pick9.py` writes the best listener dir (F, X1, v9all, v9clean ...) to round2/listener_v9/BEST_LISTENER.txt (rule: T1c-clean accept with wrong-accept <= 10%; within 1 point break by NNCES children then ear-correct). Next GPU job v9allc = v9all continued on the clean list (lr 2e-4, 8000 steps; weights still carry the all-list history), then extension jobs v9x1.. (lr 1e-4, 3000 steps, from the best v9 run) while each one still improves; no new job starts after 07:30 PKT 12-18. Current pick: X1 3 MB (T1c 57/9, children 49/10, ear-correct 67).
- 15:20 Demo-day cutoff moved: no new listener job after 08:30 PKT 12-18, and a job only starts if its estimated end (1.5 s/step) is before 09:00, so eval + pick9 + BEST_LISTENER.txt are final by 09:15. queue9 restarted again (adopts v9clean, same guard).

## 2026-12-17 15:05 overnight auto-pilot live (demo 12-18 11:00 PKT)
- queue_overnight.py (backup .bak1217auto) + scripts/speaker_auto.py (pure rules, tested by scripts/test_speaker_auto.py, all asserts OK; `python3 scripts/queue_overnight.py --dry` prints best/switch/bake decisions with no side effects).
  1) Gate: best tag = fewest m/n/sh/l/y, then fewest vowel-heard in logs/vowtest.txt "<tag>x3" lines; needs a ruler line >= 0.536 (X2_8000's 0.566 minus 0.03; X2_8000 itself counts as 0.566). Winner -> res/BEST_SPEAKER.txt.
  2) Switch: if the current run's last 2 x3 results are both worse than the best, SIGTERM it by pid and start the next variant from the best checkpoint: Y3 (metadata_Y3, x3 alone clips, lr 1e-5) -> Y4 (same data, 5e-6) -> Y5 (metadata_Y5, x5, 1e-5) -> then <root>rN restarts of the best-scoring variant (new run dir, from the best ckpt). Each run needs 2 own x3 results before it can be switched out. One run of ours at a time, 40 GB memory guard kept. The best checkpoint is protected from disk pruning.
  3) Bake: each BEST_SPEAKER change -> scripts/bake_best.sh TAG (fixnoise -> bake -> phonrec -> pickclean, nice 10) into res/bake/<TAG>fix_p228; res/bake/BEST symlink moves only when best_clean.json exists and no bake is running. BEST now -> X2_8000fix_p228 until the Y_1000 bake finishes.
  4) Watchdog: crontab */10 scripts/watchdog_queue.sh restarts the queue if absent (crontab edit is outside the repo folder: one line, same user, next to the existing @reboot; old crontab saved in logs_crontab_backup_1217.txt).
  5) Freeze per coordinator update: no new run starts after 08:30 PKT 12-18 (running run is left alone); no new bake starts after 08:00 (a bake takes ~1 h, last bake must end by 09:15). res/bake/BEST = demo model.
- 15:05 live: queue restarted by pid, first tick switched Y -> Y3 (Y_2000 35/45 and Y_3000 31/45 both worse than Y_1000 25/45), Y3 launched 15:07:47 from runs/Y/ckpts/step1000.ckpt, lr 1e-5, metadata_Y3 (34,415 rows). xwatch_Y.sh now globs Y*.
- Y_1000 bake (v6-picked): v7 28 correct / 17 not sure / 2 wrong (X2_8000: 28/15/4), v6 mean 0.857, 46/47 >= 0.38; MOS ratio 0.96.
- 2026-12-17 15:15 Kamal leaving, laptop off. Verified on spark: speaker autopilot live (auto-switch fired 15:05: Y stopped at 3000, 3-draw best Y_1000 99/153 25/45; Y3 launched 15:07 from Y step1000, stepping 0.25 it/s at 15:14), cron @reboot + */10 watchdog, freeze 08:30 / last bake 08:00; bakeY1000 running; listener queue9 v9clean step 2700/10000, then v9allc + extensions, stop 08:30, BEST_LISTENER.txt by 09:15 (no cron watchdog for queue9). Demo 12-18 11:00: load res/bake/BEST + BEST_LISTENER into phonics-lab by 10:00.
- 2026-12-18 10:35 INCIDENT: my queue9 restart at 15:20 on 12-17 crashed 5 min later (NameError MIN_GB in the adopted-run guard). v9clean still finished (10000 steps, 17:50) but the queue was dead, so nothing ran after it: no export/eval, no v9allc, GPU idle from about 17:50 to now. Found at 10:30; fixed MIN_GB; export + eval of v9clean run by hand (files checked), pick9 re-run. No new GPU job started (past the 08:30 cutoff). v9clean (clean list, from scratch, 10000 steps), calibrated accept/wrong %: 3 MB T1c 28/5, phone-sim 22/4, Chaski 51/21, children 41/9; 5 MB T1c 24/3, phone-sim 24/3, Chaski 44/16, children 37/7. Clean data from scratch is far below X1 on adult clean clips (the web/teacher/NC data matters). BEST_LISTENER = X1 3 MB (work/expX1). Phone-recogniser judge (wav2vec2-lv-60-espeak CTC, calibrated like F/X1): T1c 38/18, phone-sim 20/13, Chaski 29/10, children 12/6, top-1 T1c 41, ear-correct accepted 15 / ear-wrong 9: far below X1 (57/9), not a teacher candidate.
- 2026-12-18 10:45 DEMO PREP: phonics-lab now serves speaker Y_1000 (fixnoise) + Y_1000 best_clean takes (laptop copy hf_upload/speaker_y1000, gitignored); listener stays F (export/ format; X1 thresholds not in app format, no time). e2e: 47/47 generations match stored takes (max diff 7e-5), mean 376 ms, no overflow at 360, 0 small targets, no console errors. Overnight: speaker autopilot ran Y3..Yr26, none beat Y_1000 (25/45); listener chain crashed 15:25 (NameError in queue9), v9clean finished but nothing after; GPU idle 17:50-08:30 for listener.

## 2026-12-18 10:45 speaker training resumed (Kamal: continue now spark is free; run until he says stop)
- State found: spark GPU idle since the 08:30 freeze (queue alive, cur Yr27 not launched). Best still Y_1000 (3-draw 99/153, m/n/sh/l/y 25/45, ruler 0.570). Yr1..Yr26 restarts all peaked 1000-2000 and were worse than Y_1000 (best Yr26_1000 28/45).
- Autopilot edits (backups scripts/*.bak1218, state queue_state.json.bak1218; all also on spark): freeze removed (STOP_NEW/BAKE_LAST = inf; the 40 GB memory guard and nice 10 kept); ruler floor now 0.570 - 0.03; should_switch needs the last 4 x3 results (2000 steps at 500 cadence) all worse than best, not 2; snap10.sh exports every 250 steps (SNAP_EVERY, was 1000) and Y-runs checkpoint every 500 (Y7 every 250); CHAIN now Y6 -> Y7 -> Y3.. -> Yr restarts; test_speaker_auto.py updated, ALL OK.
- Idea (a) = Y6: scripts/build_Y6_10.py -> data/mix/metadata_Y6.csv = metadata_Y with the 16,057 VCTK sentences cut to 25% (4,014 kept, seed 0), cut-outs/words/alone clips untouched: 14,448 rows. Warm start runs/Y/ckpts/step1000.ckpt, lr 1e-5. Launched 10:40:37 (queue pid 1091255, started by the cron watchdog at the same minute). Stepping: 10:45 epoch 0 batch 305/446 at ~1.0 it/s (alone on the GPU, ~4 min per 500 steps), ckpt step500 written.
- (b) = Y7 queued next in the chain: Y_1000 on metadata_Y3, lr 1e-5, ckpt+export every 250, ends at 1500 (auto-switch starts it when Y6 gets 4 worse results).
- 2026-12-18 11:15 Y6 gates (3-draw, 153 takes; Y_1000 = 99/153, m/n/sh/l/y 25/45, ruler 0.570): Y6_500 87/153, 24/45, ruler 0.573 (BEST_SPEAKER -> Y6_500 by the auto rule; margin of 1 take on m/n/sh/l/y is inside noise, vowel total clearly lower); Y6_1000 94/153, 27/45, ruler 0.583 (worse than Y6_500 on the key five, better ruler). Y6_1500 exported, gate pending. Bake of Y6_500 (bake_best.sh) running since 10:54; res/bake/BEST stays Y_1000fix_p228 until best_clean.json exists. Training slowed to ~0.3 it/s while vowtest/ruler/bake share the CPU. Autopilot continues: if Y6 gets 4 results worse than the best it switches to Y7 (250-step export, ends at 1500), then restarts; no freeze.
- 2026-12-18 11:20 Disk cleanup on spark at Kamal's go: deleted 183 listed paths, 1389.2 GB freed (free 363 GB -> 1.8 TB, 90% -> 52% used). Skipped 6 (listener_v6/runs, listener_v4/work, listener_v4/hf_home, sound-garden-listen/venv in use; vc-zoo/out 874 wavs; tts-zoo/repos has export/data dirs). Y6 and listener v10a still running. Manifest: round2/DELETED_2026-12-18.tsv
- 2026-12-18 11:30 HF upload (private oyekamal/phonics-models, internal/2026-12-18/, INTERNAL not for public release, 131 files, 2.6 GB, sizes verified against local, repo private before and after): speaker Y_1000 (fixnoise onnx 77359934, onnx 77359208, ckpt step1000 925386115), X2_8000 (fixnoise onnx 77359934, ckpt step8000 925386115), base alba ckpt epoch=999-step=376000 (849329588), listener X1 (1/3/5 mb onnx), v9all, app F export (thresholds, sids), README.md with scores. Staged in hf_upload/2026-12-18 (gitignored). Y_1000 check2.json not on spark, skipped.

## 2026-12-18 listener v10 (continue X1, then attack accept)
- 10:47 New queue `round2/listener_v9/scripts/queue10.py` (reads `stages10.json` each loop, never stops, one run at a time, eval of the finished run in a CPU thread while the next one trains; start needs 44 GB available, kill by pid only after 5 min and 3 readings in a row < 40 GB; requires both ONNX and both calib files before `eval_done`, then pick9.py). Cron `*/10` watchdog `scripts/watchdog_listener.sh` added on spark (crontab backup `~/crontab.bak.20261218-listener`, existing speaker lines kept). `train_tiny10.py` = train_tiny9 plus `--poswt` (loss weight on asks about the clip's own, correct sound). Earlier bug: shell quoting ate `$7` and quotes in queue10 on first starts; fixed, no run was lost.
- 10:47 v10a: init X1, all list, lr 1.5e-4, 3000 steps, seed 51 (X1 recipe: lr 4e-4, 4000 steps, from I). Step counter moved (step 3000/3000 at 11:47, 3636 s, speaker training sharing the GPU). Eval (calibrated M3, accept/wrong %): 3 MB T1c 57/8, children 48, ear-correct 67 (X1 57/9, 49, 67): same as X1, no gain. 5 MB T1c 51/7, children 46, ear 44. BEST_LISTENER stays X1 3 MB. Target 80/10 not met.
- 11:48 v10b started: init X1, lr 2e-4, 3000 steps, `--poswt 2.5`. Queued after it: v10c (poswt 4, lr 1e-4), v10d (poswt 2.5, lr 3e-4, 5000 steps), v10e (poswt 6, lr 2e-4).
- 2026-12-18 12:05 tick: Y6 stopped at 2500 (x3: 500 87/24 best; 2500 91/25), Y7 launched 11:46 from Y6 step500 on metadata_Y3 lr 1e-5. Listener v10a (X1 continued, 3000 steps) 3mb T1c 57/8 kids 48 ear 67 = ties X1 (57/9), pick stays X1; v10b running (step 900/3000, lr 2e-4, init X1). phonics-lab live on spark :8747 (https, basic auth) with Y6_500; private share artifact up.
- 2026-12-18 HF upload: oyekamal/phonics-models (private) internal/2026-12-18/speaker/Y6_500/ , 56 files: exports/Y6_500_fixnoise.onnx 77359934, exports/Y6_500.onnx 77359208, exports/Y6_500.onnx.json 8685, runs/Y6/ckpts/step500.ckpt 925386115 (md5 83ac8860 matches spark), res/bake/Y6_500fix_p228/{best.json,best_clean.json,phonrec.tsv,best_clean/*.wav x47}, data/mix/metadata_Y6.csv 1626778, scripts/build_Y6_10.py 734; internal/2026-12-18/README.md updated with a Y6_500 section.

## 2026-12-18 12:40 speaker autopilot: Y7 stopped, Y8 and Y9 queued (Kamal's instruction)
- Finding: only Y6 (VCTK sentences cut to 25%) improved the speaker; Y6_500 = 87/153 vowel heard, 24/45 on m/n/sh/l/y, worse by step 1000. Y7 (Y6 step500 + metadata_Y3, ALL sentences) is worse: Y7_500 98/32, Y7_1000 96/29. Sentence share matters; the peak may be earlier than step 500.
- Y8: scripts/build_Y8_10.py -> data/mix/metadata_Y8.csv = metadata_Y with the 16,057 sentences cut to 10% (1,605 kept, seed 0), cut-outs/words/alone clips untouched, NO oversampling (Y3's x3 copy is not a one-line reuse): 26,491 -> 12,039 rows. Warm start runs/Y6/ckpts/step500.ckpt, lr 5e-6, ckpt every 250 (export every 250 by snap10), ends 1500. Launched 12:38:46 (queue pid 2309340), stepping at ~0.4 it/s.
- Y9 (fallback, next in the chain after Y8): metadata_Y6 (25%), from runs/Y/ckpts/step1000.ckpt, lr 1e-5, ckpt+export every 250, ends 1500. Does Y6's real peak lie before step 500?
- Y7 stopped via the state file (cur=Y8; the queue's "old run still alive" rule SIGTERMed Y7 at step 1500, 12:36:46). Backups: scripts/queue_overnight.py.bak1218b, speaker_auto.py.bak1218b, queue_state.json.bak1218b (spark). Queue restarted (only the queue pid); listener processes and others untouched.
- Bug found and fixed: the switch / startup code overwrote VARS[name] with (csv, 60000, lr, "") and base = best ckpt, dropping the --every_n_train_steps=250 flag (Y7 only saved at 500/1000/1500). Y8/Y9 are now PRESET (own base, steps, extra; not overridden). CHAIN: Y6, Y7, Y8, Y9, Y3, Y4, Y5, restarts.
- Gate rule: speaker_auto BASE_RULER 0.570 -> 0.573 (Y6_500's ruler), so the floor is 0.543 = "not more than 0.03 below Y6_500". Auto-bake fires through best_ckpt when a Y8 export beats Y6_500 on m/n/sh/l/y (3-draw), then vowel total, then ruler. Y8's 250-step exports go through xwatch_Y.sh (3-draw vowtest + ruler, any Y* export). test_speaker_auto.py ALL OK. 40 GB memory guard and nice 10 kept; nothing deleted.
- 12:45 v10b (init X1, lr 2e-4, 3000 steps, poswt 2.5; trained 11:48-12:42, step counter reached 3000/3000, 3246 s) eval_done (3/5 MB ONNX + calib files checked): 3 MB T1c 50/9, children 41, ear-correct 70 (ear up 3 pts, but T1c accept down 7 vs X1 57/9); 5 MB T1c 47/6, children 39. The recall weight on the verifier loss HURTS the calibrated accept; BEST_LISTENER stays X1 3 MB (57/9, children 49/10, ear 67). Target 80/10 not met.
- 12:46 v10c (poswt 4, lr 1e-4) running from 12:42 (step 100 at 129 s). Queue after it: `avgX1v10a` (weight average of X1 and v10a, no training, evaluated by the queue after v10c), v10d (poswt 1.5, lr 1e-4), v10f (X1 recipe repeat: lr 4e-4, 4000 steps, new seed, to see whether the 57 is seed noise). v10e (poswt 6) dropped from the queue because v10b shows the trend is down. GPU never idle: queue10 never exits (watchdog restarts it, resume from 500-step checkpoints).
- 2026-12-18 13:00 Y8 gates (3-draw 153 takes; Y6_500 = 87 vowel / 24 m,n,sh,l,y, ruler 0.573): Y8_250 96/32, ruler 0.543; Y8_500 90/28 (ruler pending at write time). Neither beats Y6_500 on the key five, no auto-bake triggered. Y7_1500 109/31, ruler 0.567 (worse). Y8 still stepping (500 at 12:58); autopilot continues (Y8 to 1500 or 4 worse results, then Y9).
- 2026-12-18 14:10 PUBLIC decision (Kamal, for his LinkedIn post): audited full git history of phonics-model and phonics-lab and all HF files and history (regex secret scan of every blob, file-type and audio check, names/phones/IPs): no secrets, no audio, no third-party names. README now states research preview, non-commercial, licence per part. phonics-model GitHub public (200), HF oyekamal/phonics-models public (200). phonics-lab left private: its README still says internal and has no licence notice (needs an edit by its owner).
- 2026-12-18 14:30 PARALLEL OVERNIGHT (Kamal's request, spark, nice 10, no sudo, only ~/kamal/phonics-model). Two queues, both restarted by the cron watchdogs every 10 min. Speaker `queue_overnight.py` has lane A (Y9r1) plus lane B (Y10, then Y11 from the lane B chain). Listener `queue10.py` has lane A (v10f) plus lane B (`v11big`: 10 MB and 20 MB students from scratch, ONNX export, scored on calibrated T1c, picked by pick9.py). Gate for any lane B start: MemAvailable at least 40 GB plus the job's peak (speaker 14, listener 12), other users' GPU memory at most 8 GB, and one lane B start per 7 min across both queues (`round2/laneb_start.lock`). Lane B stops itself first when memory falls under 42 GB (speaker under 40), so 40 GB always stays free. Single queue process (flock) and atomic replace keep BEST_SPEAKER.txt and res/bake/BEST race-free; `test_speaker_auto.py` covers two concurrent runs. Fixed: listener queue10 crashed on start (`str / 1e6` in avail()), so the watchdog was looping since 14:10. Listener watchdog now starts it under nice 10. Lane B waits now: GPU shows 18-20 GB of other users' load.
- 2026-12-18 14:30 HF sync automated (Kamal's rule: spark never pushes, holds no HF token; the laptop uploads). `scripts/hf_sync.py` runs from the laptop crontab every 15 min plus at boot (sleep 120), under `flock`. It exits quietly if spark is unreachable, skips a speaker whose bake is not finished (BEST link, best_clean.json, BAKE_DONE), uploads only our own ONNX/json/ckpt and model-generated takes (explicit file list, extension whitelist, no dataset audio), never prints the token (read from ~/.cache/huggingface/token) and never touches repo visibility (public stays public). State: ~/.cache/phonics-hf-sync/uploaded.txt, log sync.log. `python3 scripts/hf_sync.py --self-check` tests the new-tag / bake-ready logic. Y9_250 is on HF at internal/2026-12-18/speaker/Y9_250 (its ckpt follows as a second step on the slow link).
- 2026-12-18 phonics-lab live on spark :8747 redeployed with speaker Y9_250 (fixnoise, md5 53edc79d matches live) + Y9_250 best_clean takes (p228), listener X1 3 MB unchanged; Compare tab label 'Y9_250, best clean takes' and model notes re-scored (RESCORE=1). Local e2e 47/47 generations match (max diff 5.6e-5), e2e_compare ALL OK; live: first 8 sounds match stored takes (max diff 5e-5), 191 compare clips all 200, no console errors. Public Orenda build untouched.

## 2026-12-18 15:20 WEEKEND PLAN: training can never run out of work (Kamal: train non-stop until Mon 12-21 09:00 PKT and beyond)
- Both queues keep their lanes; the only change is what happens when a lane has no work. Everything nice 10, only ~/kamal/phonics-model, kills by pid only, 40 GB free guard and the lane B gates (mem >= 54 GB, other users' GPU <= 8 GB, one lane B start per 7 min) unchanged. Backups `*.bak1218d` on spark.
- **Speaker generator** (`speaker_auto.gen_variant`, used by `queue_overnight.py`): after the fixed CHAIN (Y6..Y5) and after lane B's Y10/Y11 it appends `Yg<N>` variants: warm start from the CURRENT BEST ckpt (BEST_SPEAKER), metadata_Y6, lr 3e-6 / 5e-6 / 1e-5 (inner loop), explicit `--seed_everything` 1,2,3.. (outer loop), ckpt+export every 250, max 2000 steps, stopped after 4 worse 3-draw gates (lane A: switch rule; lane B generated runs: new early-stop rule). A config key (base ckpt, csv, lr, seed) is never reused; the old `<root>rN` restart (identical config every time: Y9r1 = Y9r2) is no longer reachable. History = `queue_state.json` "gen" + `logs/gen_variants.tsv`. Y9r2 (an exact repeat of Y9r1) was retired by hand (state "retire"); lane A is now Yg1 (3e-6, seed 1, from Y9_250), lane B runs Y10, then takes the next Yg.
- **Listener generator** (`listener_v9/scripts/gen10.py`, called by `queue10.py` when a lane has no pending stage; at most one per lane per 10 min; appends to `stages10.json`, which keeps the whole history, backup `stages10.json.bak_gen`): lane A = 3 MB student, init = pick9 winner (BEST_LISTENER.txt), lr 1e-4/2e-4/4e-4, new seed from 101, 3000 steps, sizes 3mb; every 4th stage = `avg10.py` weight average of the top-3 3 MB runs of the X1 lineage (no training, evaluated like any run). Lane B = 10/20 MB students continuing from the best calibrated bigger run (lr 2e-4/4e-4/1e-4, seed from 201, 4000 steps, only the better size), from scratch with a new seed only if no bigger run exists; waits up to 20 min for the newest bigger run's eval. Every stage goes through `evaluate()` (ONNX export + calibrated T1c + pick9.py, which globs export/*). Next on spark: lane A lg1 (init X1, 1e-4, seed 101); lane B lgB2 (init v11big, 2e-4, seed 201).
- **Idle alarm**: `round2/idle_check.sh` is the first line of both cron watchdogs (before their early exit). Writes `round2/TRAIN_STATUS.txt` (latest) and appends `IDLE ...` to `round2/IDLE.log` when none of our training processes ran for > 20 min while MemAvailable >= 54 GB. Logging only; tested with a fake directory.
- **Disk**: `thin()` in the speaker queue every 30 min: finished runs only (not running, not cur/curB, newest ckpt > 1 h old): delete the per-run dataset cache (5 GB) and every ckpt whose export is done unless step % 1000 == 0, a base of any variant, the global best, any past BEST_SPEAKER, or top-4 score; stale `snap10.sh` watchers of finished runs are stopped by pid. Exports, res/, logs untouched; manifest `logs/thin_manifest.tsv`. First pass freed 42 GB. Disk 1.7 TB free (53% used). Expected use: a generated run leaves about 3 GB (kept ckpts + 8 exports) and holds about 12 GB while running; 2 lanes at roughly 1.5 h per run means about 40-60 runs, so about 150-200 GB by Monday. The older guard (below 150 GB free: prune more) stays. Listener runs/export are about 0.2 GB in total.
- **STOP**: `touch ~/kamal/phonics-model/STOP_NEW` on spark = no new run or stage starts and nothing is generated, in both queues and the idle alarm goes quiet. Running jobs finish (generated speaker runs end at 2000 steps, listener stages at their step count). Continue: `rm ~/kamal/phonics-model/STOP_NEW`. To kill a job now: SIGTERM its pid (`ps -eo pid,cmd | grep train`), never pkill. Status any time: `cat ~/kamal/phonics-model/round2/TRAIN_STATUS.txt round2/IDLE.log`.
- Tests: `scripts/test_speaker_auto.py` ALL OK (+ 300 generated variants, all distinct, never empty); `listener_v9/scripts/test_gen10.py` (240 appends, no duplicate name/config/avg).
- 2026-12-18 Y11_500 deployed everywhere Y9_250 was: 3-draw gate 77/153 extra vowel (Y9_250 87), m/n/sh/l/y 20/45 (23), ruler 0.577 (0.560). Spark live app (fixnoise onnx md5 231f962a, best_clean takes of Y11_500fix_p228), public Orenda build (phonics-lab/ + models page row), HF oyekamal/phonics-models latest/speaker + model card. Listener X1 3 MB unchanged.
- 2026-12-18 19:45 Listener size test done: v11big 10 MB T1c 51/5, 20 MB 42/7 vs X1 3 MB 57/10. Bigger students did not beat X1 on accept rate; 10 MB trades accept for fewer wrong accepts. The ~57% ceiling is data-bound, not size-bound: next lever is more correct isolated-sound recordings, not a bigger student. lg1 49/8, lg2 47/8 (generated, not better). Speaker best still Y11_500 (77/20), deployed 18:20.
- 2026-12-19 Yg9_250 deployed in place of Y11_500 everywhere (same steps as the 12-18 Y11_500 deploy): 3-draw gate extra vowel heard 75/153 (Y11_500 77), m/n/sh/l/y wrong 18/45 (20), ruler 0.570 (0.577, slightly worse, so not better on every test). Spark live app (fixnoise onnx md5 c87cfe8e, best_clean takes of Yg9_250fix_p228, Compare label Yg9_250; listener X1 3 MB unchanged, md5 b8f21609), public Orenda build (phonics-lab/ + models page row), HF oyekamal/phonics-models latest/speaker + model card (public, visibility unchanged).
- 2026-12-19 04:35 Gate backlog fix (by hand; the backlog agent made no change in 2 h and was stopped): 25 Yg exports were unscored (~2 h lag; 2 lanes export ~1 per 5 min, the 3-draw gate does ~1 per 7-8 min). Changes: speaker_auto.GEN_STEPS 2000 -> 1000 (every best peaked at step 250-500; new generated runs only); xwatch_Y.sh scores early steps first (sorted by step), 3-draw only for Y* (single-draw skipped, the gate reads x3), skips generated Yg exports above step 1000 (listed in logs/xwatch_skipped.txt, exports kept); watchdog_queue.sh now also restarts xwatch (it had no restart at all). Queue restarted (adopted Yg18, Yg19); xwatch restarted, first pick Yg16_250. Backups *.bak1219.
- 2026-12-19 Listener T2 (new frozen test: 6,585 rows, 1,037 correct / 5,548 wrong, 51 speakers, 47 sounds; thresholds fitted on calibration side only, shipped S25 per-sound calibration at x=0.10; CI = speaker bootstrap): accept / wrong-accept, and accept when the threshold is picked on T2 for 10% wrong-accept (oracle, optimistic). X1 3 MB 80.4 / 17.1, oracle 68.0. F 78.4 / 17.9, oracle 66.4. v10a 80.9 / 17.0, oracle 66.1. Teacher v6 84.2 / 15.5, oracle 74.5. Wrong accepts come from added-vowel, artefact and schwa clips (28-35% each; teacher 22-32%); neighbouring and random sounds are 1-3%. TTA (3 or 5 shifted/cropped variants), shrink k and extra calibration rows gave no gain (within 1.5 points). Distillation-data check: only 26,345 of the 47,473 VCTK cuts are machine-passed and unapproved (30,756 pass; 4,406 approved). Built scripts/ds11.py + train_tiny11.py (teacher-gated pseudo-label VCTK cuts, same-voice "muh" negatives asked as the consonant, child-voice resample x1.15-1.45) and queued lane-A pd1 (lr 1e-4, 3000 steps) and pd2 (lr 2e-4, 4000 steps), both init X1, behind lg19; scripts/t2_watch.py on spark scores pd* on T2 (t2, cal, p7) after queue10 exports and T1c-evals them.
- 2026-12-19 07:45 WIDER TAKE SEARCH (res/bake2 on spark, no deploy, existing bakes untouched, nice 10): Yg9_250 x 4 voices (p228 p236 p232 p237), Y11_500 x 2 and Yg7_500 x 2 (consonants only), grid T x ns {.2,.5,.8} x nw {0,.3} x 2 draws (~20k takes), each scored by phonrec (vowel heard / target heard), teacher listener v6 and (held-out) tailvowel10. Same-critic table over the 47 takes, hold17 = the 17 held/glide consonants: current (Yg9_250 p228 best_clean) vowel heard 5/17, clean (target and no vowel) 10/17, target heard 34/47, v6 mean 0.827; wider, p228 only (3 models) 5/17, 12/17, 44/47, 0.832; wider, any voice 4/17, 13/17, 45/47, 0.905, v6 >= .38 47/47. Still vowel heard: ng, th-quiet, zh, w (recogniser hears a vowel in every candidate). Tail trim (posterior-guided cut + 15 ms fade, 1114 cuts tested, 25 passed) never changed a winner: untrimmed clean takes already existed where trim worked. Held-out tail energy (tailvowel10) shows no gain (mean tail_db 2.38 current, 2.12 wider p228, 2.76 wider any), so the gain is on the selection critics only. Winners mix 8 model/voice pairs (any-voice set), a product problem; p228-only set is the safe one. Model-level 3-draw vowtest unchanged (Yg9_250 75/153, Y11_500 77, Yg7_500 79). Scripts: round2/speaker_r10/scripts/bake2_{lib,search,pick,trim,audit,page}.py, bake2_run_rest.sh. Private page: phonics-review-pages/phonics_bake2/index.html (not published, not sent).
- 2026-12-19 09:40 pd1 (pseudo-label distillation on 26k unused VCTK cuts + muh negatives + child-voice aug) = X1 on T2: oracle accept at 10% WA 68.4 vs X1 68.0 (teacher 74.5); T1c 3mb 50/11, 5mb 55/8. Not deployed. Key finding: the TEACHER itself wrongly accepts added-vowel (29%) and schwa/'muh' (34%) clips, so distillation inherits the fault. Next: a separate tiny added-vowel detector combined with X1 (agent running).

- 2026-12-19 12:00 BROADER WEEKEND SEARCH (Kamal 10:50: "do all sorts of training"; 30 Yg lr/seed runs were all worse, pd1 tied X1 and the teacher itself accepts added-vowel/muh clips). New families are in the SAME generators, automatic, gated and never-idle (lane gates, 40 GB floor, nice 10, kill by pid only, backups `*.bak1219b` on spark); queues restarted by pid at 11:48 (speaker queue_overnight pid 2057526, listener queue10 pid 2231854, both ADOPTED the running Yg35/Yg36 and lg23/lgB22, nothing killed). **Speaker** (`speaker_auto.FAMILY`, rotation Ys -> Yw -> Yf = 1 in 3 each, 1000 steps max, scored by the same x3 gate; plain Yg retired from the rotation; config of every run in `logs/gen_variants.tsv`, 9th column = family): `Ys<N>` strict-clean (`metadata_Ys.csv`: `strict_scan10.py` phone-recogniser pass over the 965 flag-250 stop/ch rows cleanvow_all10 had skipped + 324 weak-sound VCTK cuts; `build_strict_10.py` drops every flag-250 clip with a vowel heard after its target (stops: 99/100 stop-b, 93/99 stop-d, 157/169 stop-g have one, floor 80 clips per stop because the x3 gate does not test stops) and no-vowel-but-target-not-named clips once a sound has >= 150 proven-clean ones; 13,713 rows vs 14,448; the weak-sound cuts could not be re-cut: 0 of 324 had the vowel after the target) from the CURRENT BEST at lr 3e-6/5e-6/1e-5; `Yw<N>` weak-sound focus (`metadata_Yw.csv` = Ys + l y ng r w qu zh th-quiet clean clips x3-x8 to ~240 each, 15,289 rows) from the best at LOWER lr 1e-6/2e-6/3e-6; `Yf<N>` fresh base (Ys mix from the Piper alba base lr 5e-5, then X2_8000 lr 2e-5, alternating). First queued: Ys37 (next free lane after Yg36/Yg35 end at 1000 steps), then Yw38, Yf39. **Listener** (`gen10.py`, `queue10.py` now has `build_cmd`, per-stage env/args/teacher/verifier, a teacher stage with its own peak): lane A `se<N>` students with stronger hard negatives (ds11 `AVn` cross-voice added vowel + `Muh`; MUHMIX 0.15-0.25, AVMIX 0.10-0.20, `train_tiny11 --hardneg` = every negative wrong by hard label only, no KD toward the teacher), from the pick9 winner; lane B `tf<N>` FIX THE TEACHER (`train_teacher11.py`: fine-tune the v6 xlsr teacher with muh/added-vowel/letter-name/artefact clips as class 47 + KL anchor to the old teacher, then `verify11.py` retrains the verifier with 12k muh/added-vowel BAD rows, then packages `runs/tfN/teacher_tfN.pt`), ONE stage at a time, needs 56 GB free to start (peak 16); `td<N>` 3 MB students distilled from a finished tf teacher (3 per teacher, lane A, generated first once a teacher is ready). First queued: se1 (after lg23, ~20 min), tf1 (after lgB22, ~40 min). `t2_watch.py` now scores prefixes pd td se (students, ONNX) and tf (teacher, GPU `score_t2.py ... big`, analysed as `teacher_tfN`), watchdog restarts it. **Smoke tests (before queuing, all passed, artefacts deleted, 9 GB)**: speaker 8-step runs of Ys, Yw, Yf-alba, Yf-X2_8000 on 530-610-row mini mixes: checkpoints at 4 and 8, ONNX export (77,359,208 B), 1-draw vowel test scored; listener se: 20 steps, ONNX export, T1c calibrated (51/9, 20 steps only) and T2 t2/p7/cal + analysis; tf: 12 steps, verify11 (400 muh/av rows), package, T2 `big` on t2 + p7 + analysis (a 12-step teacher already showed AV 8% / SCHWA 8% wrong accept at S25 vs 28-36% for X1 on T2: NOT a result, 12 steps, bs 8, the verifier saw synthetic muh like T2's); td: 20 steps with the smoke teacher/verifier. Memory: one early speaker smoke collided with two lane starts and MemAvailable touched 35 GB for about 2 minutes (my smoke killed by pid at once, then redone on mini data, peak 5 GB); all later runs stayed at >= 49 GB. `round2/RELEASE_MONDAY.md`: freeze Mon 2026-12-21 08:00 PKT, what is deployed where (spark live app, Orenda public build + models page, HF latest/ with train weights, GitHub README), gates: speaker (vowel + m/n/sh/l/y) <= 89 (now 75 + 18 = 93), listener T2 oracle accept >= 71 (X1 68.0) or added-vowel wrong accept halved.
- 2026-12-19 ADDED-VOWEL DETECTOR (listener_v9/scripts/{build_av,train_av,score_av,analyze_av,diag_av}.py; model on spark listener_v9/av/av2/av.onnx md5 6d32a474, not committed). Tiny binary "is there a vowel/schwa after the target consonant?": 84k params, 0.34 MB ONNX (opset 13, ops Conv/MaxPool/Relu/ReduceMean/Gather/Gemm/Sigmoid only), inputs `logmel` [1,1,64,98] = the listener's own prepare() output + `sid` int64 [1]; output p_vowel. 0.36 ms per call on spark (1 thread, loaded box), 0.57 ms on the laptop CPU; the log-mel is already computed for the listener, so no extra feature cost. Data: train-split speakers only (assert: no T2/cal/p7 speaker; 'piper' TTS excluded; Hillenbrand child-group tails removed, no child recordings), 100k synthetic clips, y=0 clean consonant clip, y=1 same clip + same-voice or other train-speaker vowel tail (30-200 ms, level 0.4-1.3, 0-30 ms crossfade; 35% by lib6.added_vowel), Chaski train clips drawn 3x, 35-50% phone-degraded; vowel asks are n/a (detector skipped). Rule: consonant ask accepted only if X1 accepts AND p_vowel < d; d=0.408 fitted on pairs7-val + CAL only. T2 oracle (accept at 10% macro wrong-accept, speaker bootstrap CI): X1 67.9 [58.8-77.3], X1+detector 78.0 [67.9-85.9], paired delta +9.2 [+5.1,+13.3], teacher v6 74.4. At X1's accept: AV wrong-accept 14.9 -> 4.2, SCHWA 16.5 -> 4.8, ART 22.2 -> 23.2 (unchanged). Calibrated S25 (x=0.10): accept 80.4 -> 77.6, wrong-accept 17.1 -> 10.0, AV 28.8 -> 6.8, SCHWA 32.2 -> 7.7, ART 34.2 -> 35.9. CAVEATS: (a) fails on Chaski real crowd-phone clips (2+ s long): flags 73.5% of the correct chk consonant clips (internal val on Chaski: 0.60 acc), so those clips need the detector skipped or a Chaski-like fit set; on t1c / chk_vc it flags 5-7% of correct clips and 77-100% of AV/SCHWA. Without the chk stratum the gain is +6.3 [+2.4,+9.8]; consonant asks only +7.9 [0.0,+15.1]. (b) at the oracle point ART wrong-accept rises 22 -> 37 because the X1 threshold relaxes; detector does nothing for artefacts. (c) d was fitted on cal that has no Chaski-like rows. App use (NOT changed, Kamal decides): load av.onnx next to the listener model; for a consonant target run it on the same logmel, reject if p_vowel >= 0.408 (then re-fit the X1 thresholds with the gate on); skip for vowel targets. Superseded v1 (included child Hillenbrand tails) deleted from spark.
- 2026-12-19 12:30 Added-vowel detector (0.34 MB ONNX, 84k params, input = listener logmel + sid): X1+detector T2 oracle accept 78.0 [67.9-85.9] vs X1 67.9 and teacher 74.4; paired gain +9.2 [+5.1,+13.3]; AV wrong-accept 14.9->4.2, SCHWA 16.5->4.8 (at X1's accept). Caveat: flags 73.5% of 147 'correct' Chaski crowd-phone consonant clips as added-vowel; without Chaski gain +6.3. Not shipped: agent checking whether Chaski labels contain real vowels vs detector failing on phone audio; app integration only on a branch until Monday freeze.
- 2026-12-19 CHASKI CAVEAT CHECK for the added-vowel detector (listener_v9/scripts/chk_phonrec.py, independent wav2vec2-espeak phone recogniser, T2 waves in memory only). Control (clean web T1c correct consonant clips, n=84): 36% end in a vowel, 1.1 phones per clip; AV-built clips 87-100% end in a vowel, so the recogniser separates vowel-carrying from pure sounds. T2 Chaski "correct" consonant clips (n=147, 2 s+ phone clips): 100% contain a vowel phone, 83% (detector-flagged, n=107) / 88% (not flagged, n=40) end in a vowel, 4.7-5.0 phones per clip: they are multi-phone speech (letter names, "buh"-type), labelled correct leniently. So the 73.5% flag rate is mostly the labels, not a detector error; but the flag does not track the recogniser either (about 78% of the few vowel-final-free Chaski clips are flagged as well), so the detector is not validated on long phone speech. d=0.408 kept; no retrain, no phonics-lab branch yet: the coordinator gate (Chaski correct-flag <= 15%) cannot be met without making the detector blind to vowels in that data. Needs a decision.
- 2026-12-19 14:00 Kamal could not find the weights in the nested phonics-models repo. Made two clean PUBLIC HF repos with the weights at the root and a 3-step README: oyekamal/phonics-speaker (speaker.onnx Yg9_250, say.py, sounds.json, takes/, config.json; train/Yg9_250_step250.ckpt uploading) and oyekamal/phonics-listener (listener_X1_tiny_3mb.onnx, check.py + scorer, thresholds, train/X1_3mb.pt + tiny.py/tiny5.py/load_pt.py). Quickstarts tested logged out with 'hf download' (huggingface-cli is gone in new huggingface_hub): say.py m -> m.wav; check.py cons-s take as s -> correct (p=0.69), as m -> wrong. phonics-models card now points to both. Future deploys must update these two repos too.
- 2026-12-19 ADDED-VOWEL DETECTOR v3 (phone-channel retrain, coordinator's restated gate) -> FAILS gate (c); no phonics-lab branch built, stopped as instructed. Scripts: build_av.py (PHONE=0.7 MULTI=0.25: 300-400/3000-3800 Hz band-limit, 8 kHz mu-law codec, room reverb, noise floor 5-32 dB SNR, level 0.08-0.9, lead 0-1 s / trail up to 1.5 s silence (total <= 2.5 s because prepare() cuts at 2 s), 25% longer multi-phone clean-ending bases = same consonant repeated 2-3x or two consonants), build_ph.py (phone-ised eval rows: fixed chain 300-3400 Hz + mu-law + 15 dB white noise + pad to 2 s of clean T1c/chk_vc rows -> t2_ph; of clean CAL rows -> cal_ph), score_ph.py, analyze_av.py (CALPH=1 re-fits d on p7+cal+cal_ph, never T2), gate_av.py. Model av3 on spark listener_v9/av/av3/av.onnx: 170k params, 0.68 MB, 0.68 ms/call (1 thread, loaded box); 100k samples, 8 epochs, no child recordings, no T2/cal/p7 speakers. d=0.369. Numbers (X1 alone -> X1+detector): (a) T2 oracle 67.9 -> 77.3 [67.4-85.3], paired +8.8 [+5.2,+12.5] PASS (>=71); (b) at X1's accept AV wrong-accept 14.9 -> 3.6, SCHWA 16.5 -> 4.0 (ratio 0.24) PASS; (c) correct-flag: T1c clean 4.8%, chk_vc clean 21.4%, T1c phone-ised 21.4%, chk_vc phone-ised 71.4% (gate <=15%) FAIL; Chaski clips the recogniser confirms vowel-free (n=23) 69.6%; (d) catch on phone-ised AV 80.0% (T1c) / 100% (chk_vc), SCHWA 100% / 100% PASS. Before (av2, no phone aug): phone-ised correct flagged 78.6% (T1c) / 88.1% (chk_vc), so phone augmentation helped a lot on T1c (79 -> 21) but not enough; chk_vc (voice-converted) stays high even clean (7 -> 21%), it may carry VC artefacts. Internal val (phone-aug + multi-phone, harder): acc 0.85, Chaski-train clips 0.57. Calibrated S25: accept 80.4 -> 76.4, wrong-accept 17.1 -> 9.8, AV 28.8 -> 5.2, SCHWA 32.2 -> 5.9. Next lever if wanted: more/real phone-recorded vowel-free consonants for training (the recorder, not the augmentation chain, is the gap), a per-condition d (phone rows get a higher d), or ship only the clean-condition gate.
- 2026-12-19 16:05 Dropped the Yf (fresh base) family from the speaker rotation: at the 1000-step cap it plateaus at ~120/153 vowel, 35/45 (Yf39 1000: 125/35, Yf45 750: 119/35) and never converges. Rotation now Ys/Yw. Queue restarted by pid, adopted Yf48 + Yw47. Test updated, ALL OK.
- 2026-12-19 17:50 Teacher-fix root cause (agent): negatives were VCTK splices the teacher already rejected (95%); T2's AV/SCHWA failures sit in the real crowd-phone (chk) stratum. New AVc negatives built from real train phone clips + vowel tails. Short check tfc1 (400 steps): T2 oracle 80.5 (v6 74.5), AV 3.6% (28.8), SCHWA 3.3% (34.4), overall WA 6.3% (16). CAVEAT: AVc negatives use the same construction recipe as T2's AV clips (speakers disjoint) -> part of the gain may be recipe-matching; needs a check on independent real added-vowel recordings before shipping; thresholds must be refitted. tf5 (fixed recipe, 800 steps) queued; td5a-c students from it will jump the lane-A queue. Listener queue restarted to load new gen10 (skip_td on tf1-4); adopted td3 + tf4.
- 2026-12-19 NATURAL ADDED-VOWEL CHECK of teacher_tf5 (independent real clips, no splice): set = T2 Chaski correct consonant clips the phone recogniser (phonrec10) hears a vowel after the target, 140 clips / 11 speakers (NAT_VOWEL); clean control 30 clips / 3 speakers (T1c clean + 1 Chaski; thin). Accept % on NAT_VOWEL (S25 thresholds): v6 72.9 [64-80], tf5 31.4 [21-41], X1 58.6 [47-68]; global thr: 76.4 / 8.6 / 65.0. Relative drop v6->tf5 57% (S25) and 89% (G) vs T2-AV 60% / 92% -> REAL GAIN, not recipe-matching. NAT_CLEAN accept 70.0 -> 76.7 (S25), 70.0 -> 73.3 (G), clip Wilson 52-88. td5a-c not scored (no preds yet). Script round2/listener_v9/scripts/natural_av_check.py (runs on spark, outputs stay there); report round2/listener_v9/logs/natural_av_check.md.

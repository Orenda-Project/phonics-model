# Round 4: stops and sound quality (Piper and tiny speakers)

Tier = research, internal only. **Nobody has listened to any round 4 clip. No sound is called correct.** Every number is a machine number. The machine listener (v4) is weak (noise about 10 points, one clip per sound and voice) and never flags noise. Naturalness is UTMOS22 (a model trained on read sentences; isolated sounds are out of its domain, so only compare with the real clips, never read it as an absolute score).
Spark: `~/kamal/phonics-model/round2/speaker_r4/` (audio stays there). Scripts are in `scripts/`. Review page: `listen/index.html` (audio is local only, gitignored).

## 1. Diagnosis (3 lines)
1. **Tiny, stops:** in the round 3 training data the burst sat anywhere from 20 to 250 ms after the clip start (spread 70 to 340 ms) and some stop clips were over 1 s. A model that only knows (sound, length) learns the average of all those burst positions: a smeared half burst. On the same stop clips the listener gives 0.76 (the training clip itself), 0.53 (clip through our vocoder), 0.17 (our full model). Both steps lose, the acoustic model most.
2. **Piper, stops:** the recipe stretched stops to 0.4 to 0.5 s (the teacher ruling). Piper then adds a voiced tail after the burst: median 268 ms, real clips 25 to 80 ms. The listener hears a vowel (b as "short u", g as "short e") or a hiss. The network is fine; the length setting caused it.
3. **Quality:** the vocoder is the cause of the "robotic" sound in tiny: real mel through our vocoder is already 1.4 naturalness (real 1.9), the same as our full model's output, and its voiced sounds are too periodic (HNR 20 dB against 17.5 real). A big pretrained vocoder (Vocos, 13.5 M parameters, too large for us) only reaches 1.58, so part of the loss is the mel step itself. Piper is close to real by this number (1.7 to 1.9); int8 is not its noise source.

## 2. Stops: measured against the real approved clips
Real references: human teacher takes (41), ReadingCraft (47), website round 1. Round 1 website clips and human takes are the only ear-approved real data used. Website round 2 clips were NOT used.
What the real clips look like (medians; "tail" = voiced time more than 40 ms after the burst; "active" = time above -40 dB):
| row | burst rise dB | voiced tail ms | active ms | release noise ms | passes (of 8 stops/ch): burst, no tail, length |
|---|---|---|---|---|---|
| real human takes | 14.1 | 80 | 280 | 199 | 6, 5, 6 |
| real ReadingCraft | 9.6 | 25 | 178 | 125 | 5, 8, 8 |
| real website (round 1) | 18.2 | 45 | 328 | 215 | 7, 6, 5 |
| Piper r2b (old recipe) | 15.2 | 268 | 442 | 395 | 8, **1**, 7 |
| Piper r4 | 12.3 | 55 | 175 | 142 | 7, 8, 8 |
| tiny r3 Alice (old, Piper lengths) | 12.2 | 100 | 248 | 182 | 8, 5, 8 |
| tiny r4 Alice | 11.7 | 45 | 218 | 160 | 8, 8, 7 |
Rules used (simple, set from the real ranges): burst present = rise of 2 to 10 kHz energy at least 8 dB; no vowel tail = voiced tail up to 100 ms (p t k ch) or 160 ms (b d g j); length = active 120 to 500 ms. The burst is present in every speaker clip even when the listener fails, so the failure is not a missing burst; it is the tail (Piper) and the burst position (tiny). The burst level and position checks do not separate tiny r3 from tiny r4; the listener does.
How training prep treated stops (checked): no loudness normalisation, no silence trim in the tiny prep (the silence before the burst was kept and varied), the 0.13 s start cut of the voice conversions is before the burst and does not touch it, mel hop 11.6 ms (one burst is one frame, so it is smeared in time by design), first 4 frames weighted x3. Piper's prep already trims to 40 ms lead and 60 ms tail, so its problem is the synthesis length, not the data.

## 3. What changed
**Tiny (own speaker, 4.8 MB fp16, deterministic):**
- Stop and ch clips cut to one shape: 30 ms before the onset, end at the last loud frame (cut at the first gap over 120 ms), 40 ms after, peak 0.8. Clips over 0.65 s dropped (`prep6.py`).
- First 10 frames of stop clips weighted x4 in the mel loss, stops sampled twice as often, hold-stretch keeps 8 start frames (`train_ac4.py`).
- Hard gate on every training clip: exact silence before the onset and after the release (`prep7.py`), plus the same gate inside the exported model (`export4.py --gate -8.5`). Output noise floor -37 dB to -46 dB.
- Vocoder fine-tuned on 3.5 h of clean open studio speech (VCTK, CC BY 4.0, 60 speakers, trimmed) mixed with LibriTTS and our clips, with a short-window STFT loss for bursts and stops sampled 3x. Only 6000 of 20000 planned steps were used (the shared box was slow); it gave a small, noisy identity gain (+2 to +15 points on 3 voices), no naturalness gain.
- Lengths: each sound at its natural length (median of its training clips, `natural_lengths.json`; stops about 0.2 to 0.3 s).
**Tried and not kept:**
- Clean-tier training data (only converted clips with naturalness at least 1.4, edge noise at most -25 dB, hiss at most -45 dB): the noise floor became -56 dB but identity fell (Alice 60% to 51%, other voices 32 to 40%) because 670 clips were dropped. Strict cut (naturalness 1.6) and real-clips-only variants were started and stopped for time and not scored; the strict cut leaves 2 to 7 clips for several stops. Final model: all data, silence gated, instead.
- Piper noise setting sweep (0, 0.2, 0.4, 0.667): no effect on naturalness (1.76, 1.80, 1.71, 1.56 at 0.667), no listener gain. Kept 0.
- Piper int8 against fp32: naturalness 1.76 against 1.71, hiss the same. int8 is not the noise source. Size limit not needed.
- Re-conversion of more stop clips (new Seed-VC seeds/voices): **not done** (time). Stops still have only 6 to 56 training clips each (ck 6, p 12).
**Piper (r2b int8, 19.5 MB):** same weights, new recipe: stop length scale x0.35 and the output gate (`export/recipe_r4.json`, `say_r4.py`). No retraining.

## 4. Before and after (listener v4, same script as the cross-test, 47 sounds; stops = p b t d ck g j)
| row | all 47: top-1 | mean p | accept@10% | stops p b t d ck g j: top-1 | mean p | accept | ch: top-1 |
|---|---|---|---|---|---|---|---|
| real clips (T1, unseen) | 52% | 0.41 | 55% | 41% | 0.37 | 41% | 100% |
| Piper r2b (old, int8) | 60% | 0.48 | 57% | 14% | 0.10 | 14% | 0% |
| Piper r4 (stops x0.35 + gate) | 68% | 0.55 | 68% | 71% | 0.62 | 71% | 100% |
| tiny r3 Alice (old, Piper lengths) | 51% | 0.37 | 57% | 14% | 0.13 | 14% | 0% |
| tiny r3 Alice natural lengths | 62% | 0.42 | 62% | 43% | 0.24 | 29% | 100% |
| tiny r4 Alice (natural lengths) | 53% | 0.38 | 62% | 43% | 0.35 | 57% | 0% |
| tiny r3 v01 | 49% | 0.34 | 47% | 29% | 0.18 | 29% | 0% |
| tiny r4 v01 | 55% | 0.40 | 57% | 71% | 0.56 | 71% | 100% |
| tiny r3 v03 | 34% | 0.29 | 38% | 0% | 0.05 | 0% | 100% |
| tiny r4 v03 | 38% | 0.30 | 38% | 43% | 0.22 | 29% | 100% |
| tiny r3 v08 | 40% | 0.28 | 45% | 29% | 0.16 | 29% | 100% |
| tiny r4 v08 | 55% | 0.38 | 55% | 57% | 0.36 | 43% | 100% |
| tiny r4 Alice, stops at 0.45 s | 49% | 0.36 | 53% | 43% | 0.34 | 43% | 100% |

per stop, mean p(intended) (one clip per row and sound; real = T1 mean)

| row | p | b | t | d | ck | g | j | ph-ch |
|---|---|---|---|---|---|---|---|---|
| real clips (T1, unseen) | 0.48 | 0.32 | 0.43 | 0.32 | 0.42 | 0.31 | 0.40 | 0.95 |
| Piper r2b (old, int8) | 0.07 | 0.01 | 0.01 | 0.51 | 0.01 | 0.01 | 0.06 | 0.03 |
| Piper r4 (stops x0.35 + gate) | 0.85 | 0.01 | 0.89 | 0.94 | 0.83 | 0.00 | 0.84 | 0.92 |
| tiny r3 Alice (old, Piper lengths) | 0.01 | 0.02 | 0.71 | 0.01 | 0.09 | 0.03 | 0.06 | 0.03 |
| tiny r3 Alice natural lengths | 0.04 | 0.04 | 0.85 | 0.16 | 0.52 | 0.02 | 0.03 | 0.89 |
| tiny r4 Alice (natural lengths) | 0.41 | 0.20 | 0.91 | 0.27 | 0.02 | 0.01 | 0.65 | 0.15 |
| tiny r3 v01 | 0.57 | 0.09 | 0.37 | 0.02 | 0.06 | 0.01 | 0.15 | 0.29 |
| tiny r4 v01 | 0.72 | 0.76 | 0.90 | 0.71 | 0.10 | 0.00 | 0.74 | 0.91 |
| tiny r3 v03 | 0.01 | 0.01 | 0.19 | 0.01 | 0.01 | 0.02 | 0.08 | 0.92 |
| tiny r4 v03 | 0.52 | 0.05 | 0.81 | 0.02 | 0.01 | 0.01 | 0.08 | 0.92 |
| tiny r3 v08 | 0.06 | 0.45 | 0.11 | 0.02 | 0.01 | 0.02 | 0.43 | 0.94 |
| tiny r4 v08 | 0.82 | 0.62 | 0.71 | 0.02 | 0.11 | 0.01 | 0.20 | 0.92 |
| tiny r4 Alice, stops at 0.45 s | 0.00 | 0.94 | 0.84 | 0.00 | 0.03 | 0.57 | 0.02 | 0.18 |

quality (mean over clips; floor and hiss in dB re the clip's active level, lower = cleaner; naturalness = UTMOS22 1-5)

| row | n | naturalness | noise floor dB | edge level dB | hiss dB | HNR dB | 4-8k vs 0-4k dB |
|---|---|---|---|---|---|---|---|
| real human (41) | 41 | 1.91 | -27 | -27 | -50 | 17.7 | -26.0 |
| real ReadingCraft (47) | 47 | 1.94 | -43 | -48 | -60 | 17.3 | -31.8 |
| r3 vocoder copy of real human | 41 | 1.37 | -28 | -28 | -50 | 20.2 | -26.4 |
| r3 vocoder copy of real ReadingCraft | 47 | 1.40 | -44 | -50 | -59 | 20.3 | -32.1 |
| pretrained Vocos copy human (13.5M params, reference only) | 41 | 1.57 | -25 | -25 | -48 | 15.4 | -25.6 |
| pretrained Vocos copy ReadingCraft | 47 | 1.60 | -40 | -44 | -57 | 14.8 | -31.5 |
| Piper r2b int8 (old) | 47 | 1.76 | -39 | -39 | -58 | 13.3 | -24.4 |
| Piper r2b fp32 | 47 | 1.71 | -37 | -37 | -58 | 13.9 | -24.1 |
| Piper r1 fp32 calm | 47 | 1.93 | -39 | -41 | -59 | 13.8 | -24.2 |
| Piper r4 | 47 | 1.67 | -60 | -62 | -70 | 13.0 | -25.3 |
| tiny r3 Alice (old) | 47 | 1.37 | -38 | -42 | -57 | 18.9 | -30.6 |
| tiny r4 Alice | 47 | 1.37 | -46 | -46 | -62 | 18.5 | -31.7 |
| tiny r4 v01 | 47 | 1.38 | -44 | -45 | -62 | 17.6 | -31.2 |

Reading it:
- **Piper:** stops 1 of 7 to 5 of 7 right, ch from wrong to right, all 47 60% to 68%. Well beyond the 10-point noise for the stops (7 clips, but p, t, d, ck, j and ch all moved in one direction). Still wrong: b and g (heard as a vowel).
- **Tiny:** on the same lengths Piper got, stops score badly (14%); at natural lengths the old model gets 43% and the new one 43% on Alice but better on the other voices (v01 29% to 71%, v03 0% to 43%, v08 29% to 57%). All 47 sounds: Alice 51% (Piper lengths) or 62% (natural lengths) to 53%, other voices +4 to +15 points. That is inside or at the edge of the noise: **I do not claim an all-sound gain for tiny**, only the stops on the other voices. Still wrong: g and ck everywhere, d on Alice, p on Alice.
- **Length matters more than the model for stops.** Stops at the teacher ruling length (0.45 s) score 43% on Alice (same as natural, one clip moves it) and for the other voices the natural length is higher (v01 71% natural; I scored 0.45 s only for Alice and the pre-vocoder-tune model; r13: v01 43%, v03 29%, v08 43%). The ruling says 0.4 to 0.5 s; the machine prefers 0.2 to 0.3 s and so do the real ReadingCraft clips (active 178 ms). Options for the owner: keep the sound short and pad silence to 0.45 s (`say_r4.py --stop_total 0.45` for Piper; pad for tiny), or listen and decide. Not decided here.
- The real clips reach only 41% on stops on this listener (unseen speakers), so the listener is not a ceiling; the speaker numbers are not "better than real".

## 5. Sound quality (the owner's "robotic and background noise")
Measured on the 41 human takes and 47 ReadingCraft clips and on the models' 47 clips. Noise floor = quietest 10% of frames minus the loud part; edge = first and last 30 ms of the file; hiss = 6 to 11 kHz in the quietest frames; HNR = how periodic the voiced parts are.
Stop criterion from the owner: noise floor within 3 dB of the real clips and naturalness within noise of the real clips.
- **Noise floor: reached for ReadingCraft (tiny -46 against -43 dB; Piper r4 -60 dB), and both are cleaner than the human takes (-27 dB; the teacher recorded in a noisy room).** The old models were at -38 to -39 dB. The gate gives exact silence before and after the sound; it does not remove noise inside the sound.
- **Naturalness: NOT reached for tiny.** 1.37 against 1.9 for real clips; the vocoder alone gives 1.37 to 1.40. The VCTK fine-tune did not move it in 6000 steps. Piper r4 1.67 (r2b 1.76, r1 1.93): within about 0.1 to 0.25 of real; the gate costs a little.
- Tiny's voiced sounds are too regular (HNR 18 to 23 dB against 17.5): this is the likely "robotic" cause. A noise-excited branch in the vocoder is the next thing to try.
- Piper "noise" was not reproduced by these numbers (hiss -58 dB, same as real). Its robotic character probably comes from the fixed (noise 0) prosody; the sweep did not change naturalness. The owner's ear must say what he hears.
- The listener never flags noise, UTMOS is out of domain for isolated sounds: **treat these as hints, not verdicts.**

## 6. Files and sizes
- Tiny: `round2/speaker_tiny/export/final4/` (new): `tiny_speaker_fp16.onnx` 4.79 MB (limit 6 MB), `tiny_speaker_fp32.onnx` 9.43 MB, meta, `natural_lengths.json`, `say_example.py`. Old `final`, `final2`, `final3` kept. 8 ms per 0.7 s sound on one thread. Deterministic (same input, same wave).
- Piper: `round2/speaker_piper/export/piper_phonics_r2b_int8_r4.onnx` 19.5 MB (same weights as r2b int8) + `recipe_r4.json`, `say_r4.py`, `r4gate.py`. Old files kept.
- Listening page: `round2/speaker_r4/listen/index.html` (47 sounds, reference first, old models, new models, review controls, download/copy/import; builder `scripts/build_review_page.py`, reusable). Downloaded reviews go in `round2/reviews/` (README there).
- Scripts: `scripts/` here (stopfeat, sigcheck, ladder, diag_stops, quality, score_clips, synth_tiny, piper_sweep, run_tiny_eval, build_review_page, ...), and `round2/speaker_tiny/` `prep6.py prep7.py train_ac4.py train_voc4.py export4.py prep_vctk.py`. Text results in `results/`.

## 7. Still wrong
Piper b and g; tiny g, ck, and p/d on Alice; tiny naturalness (vocoder); stop length against the 0.4 to 0.5 s ruling is undecided; tiny voices other than Alice are weaker (38 to 55%); schwa, short u, short oo, l remain label-noisy or wrong as before (not worked on).

## 8. Not verified
- No human listened. The review page is untested by a person (it was tested by a script: verdicts, autosave, download, reload).
- UTMOS and the listener are out of domain / weak. One clip per sound and voice; one Piper seed (noise 0 is deterministic).
- The vocoder fine-tune stopped at 6000 of 20000 steps; the strict-tier and real-only variants were not scored; no light pitch/formant-shift variant; no extra converted stop clips; Piper was not retrained (so b and g are unchanged by training).
- The teacher has not reviewed anything; the stop length ruling was not tested by ear.
- Final tiny is `ac_r13` + vocoder `vocQ1` step 6000, chosen by listener scores that differ by less than the noise from r13 + the old vocoder.

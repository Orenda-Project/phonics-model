# Critic R1: can a builder execute PLAN.md with nobody to ask?

Reviewed: `PLAN.md` (810 lines, read in full). Bar: Piper `docs/TRAINING.md` (piper1-gpl, main; 465 lines, read in full). Checked against `research/01-data.md`, `research/03-eval-and-evidence.md` and the real folders under `/home/oye/Documents/free_work/sound-garden-refs/`.

Path check: every reference-audio folder PLAN.md names exists (`human-ak2`, `phonics-studio-local/rc`, `phonics-studio-local/voices/uk|us`, `taleemabad-english-phonics`, `readingcraft-local`, `jugnu-baseline`, `tts-spellings/KAMAL_RESEARCH.md`, `taleemabad-urdu-letter-sounds`). Two rows omit the base folder `sound-garden-refs/` (L125 and L121-L123 onward), so a builder has to guess the base. Repo items `inventory/`, `tools/record/` do not exist yet, as expected for M0.

## Findings, most serious first

1. **Neither model can be trained from the plan as written (L434-L444, L450-L458, L403-L418).** Piper's guide gives a full command with every required flag. PLAN.md Plan B step 5 is `python3 -m piper_tts.train fit ... --data.data_type phoneme_ids --model.warmstart_ckpt <medium.ckpt>` with `...` standing in for the required flags: `--data.voice_name`, `--data.csv_path`, `--data.audio_dir`, `--model.sample_rate 22050`, `--data.cache_dir`, `--data.config_path`, `--data.batch_size` (guide L48-L59). It also omits `--trainer.max_epochs`. Without it the anneal falls back to 0.999875 and a warning is logged (guide L183-L187), so the "about 2,000 epochs" in L456 is never set. Step 7 (L458) is `export_onnx ...`; the guide needs `--checkpoint` and `--output-file`, and the output must be named `<lang>-<name>-medium.onnx` with the training JSON beside it (guide L427-L435). Checkpoint choice (last.ckpt vs best val_mos) is unspecified (guide L388-L394). Plan A has no code: `a_tiny.prep/train/synth/export` (L434-L442) are names only, with no losses, optimiser, learning rate, batch size, step schedule, data loader or mel normalisation. Every stage step count is a guess (L422). A builder would be writing a TTS system from nothing in M4 (L646-L654).

2. **M0 calibrates gates on clips that cannot yet be "accepted" (L607-L608 vs L248-L252, L612).** M0 step 5 loads AK2 clips as `review.status=pending`. Step 6 then calibrates on "accepted human clips", and the pass rule (L612) requires every accepted human clip to pass every gate. Acceptance happens only in M1 teacher review R01 (L248-L252). M0 cannot finish its own pass test. The plan never says whether pending clips may be used for calibration, or how many accepted clips are needed before a threshold can be set.

3. **AK2 clips may be letter names, not sounds, and they break the length gate (L120, L607; research 01 L46).** PLAN.md calls them "human teacher letter clips". Research 01 lists them as A B C ... Y (letters), each said "about twice", 1.2-3.8 s long, and "they cover alphabet sounds, not digraphs". Gate 10 (L541, zero tolerance for letter names) and gate 1 (L532, 0.55-0.90 s continuants) would reject these clips as delivered. The plan does not say whether AK2 holds the sound or the name. Calibration on it (L608, L611-L612) is undefined until someone checks.

4. **Scope of the model contradicts itself (L17 vs L36, L554, L570, L809).** L17 says a model ships "only for jobs clips cannot do: new voices and accents, blending, sounds of any length, Urdu". L36 lets a model output replace a Plan 0 clip. L554 says the shipped artefact is the hashed approved take, "not the model". L570 requires the model to reach 46/46 for the UK voice. L809 item 10 forbids shipping "the model" for the 46 sounds. The plan never says whether the app plays hashed takes or calls the model for iso sounds. M7 (L676-L684) and rows 15-16 (L584-L585) measure runtime as if the model runs in the app.

5. **E0 arm D contradicts the plan's own rule (L492 vs L809 item 11).** L809 says training from scratch on about 1 h of isolated clips "would most likely memorise" and that the model must pretrain on joined speech first. E0 arm D (L492) trains "on the same data" (about 2-5 minutes of isolated takes) with no pretraining step named. The E0 arm therefore tests the thing the plan says will fail.

6. **E0 pass rule is internally impossible (L499-L504 vs L497, L556).** It requires "by both listeners", but L497 names Kamal as the second listener and says his "Correct" alone cannot approve. L556 requires the second listener to be phonetically trained, and L497 itself says Kamal is not. The plan never names a second phonetically trained listener, so no arm can pass.

7. **The bar moved from the research without a note.** Research 03 L152 sets the UK definition of done at 44/44 and L154 uses 5 x 44 x 2 = 440 clips for letter names. PLAN.md uses 46/46 (L570) and 460 clips (L572). The change may be deliberate (qu and x added), but the plan does not say so.

8. **Pass thresholds conflict across sections.**
   - M4 pass is "fewer than 40 of 46 stops" (L652), but row 1 needs 46/46 (L570). Scores of 40-45 are unassigned.
   - Repeatability is 4 of 5 takes (L574) but the regression sample is 3 fresh takes (L560, L713).
   - Blind A/B wording: L555 and L36 say "does not prefer the human clip as the only correct one". Row 11 (L580) says "not picked as the only wrong one". Research 03 L119 uses the first wording.
   - Review path: `reviews/R01/<speaker>.jsonl` (L254) vs `reviews/<round>/<accent>.jsonl` (L559).

9. **Session timing does not add up (L162-L168, L482, L624).** L482 says takes 1-5 for 46 sounds take about 30 min, which implies about 8 s per take. Sitting 2 is takes 6-12 (about 322 takes), Block B (80 takes) and Block C (15-20 min). At the same rate that is roughly 65-75 min, not the "about 45 min" in L624. L168 says "about 90 min split into two sittings (guess)". The plan's own numbers do not fit its own schedule.

10. **E0 item count is wrong (L497).** It says "about 130 items". Each arm has 12 x 3 + 5 = 41 items. Arm P and arm D give 82. Arm V has 2 voices, so 82 more. Arm H adds 36 or more. The total is above 200 before controls. Labelled as a guess, but the arithmetic is not a guess.

11. **Blend-style decision comes too late (L674 vs L168, L620).** M6 says the blend style is "not ruled yet" (segmented or continuous). Block B is recorded in M1 sitting 2 (L168, L620) in segmented style (L163). The decision must come before M1.

12. **The blend word list does not match its label (L163 vs L180, L564).** L163 calls the 40 words "decodable CVC and CCVC words". The list includes seed, rain, boat, coin and moon, which are not CVC. Ten test words (L180) are among them. M6 needs "10 new decodable words" (L564) that are never named.

13. **qu and x are both sounds and not sounds (L52-L53, L162 vs L387).** L53 and Block A treat them as recorded sounds (sids extra-qu, extra-x). L387 says "qu and x are not symbols. They are token pairs (k w, k s)". A builder cannot tell whether they get 12 takes each or are assembled from k and w.

14. **Token contract is typed inconsistently (L361 vs L377-L385 vs L444).** L361 says `ph` is an integer symbol id. The ONNX input is int64 (L444). The example JSON uses IPA strings and a string token `"<sil_long>"` (L377-L385). No mapping from string to id is defined.

15. **Piper cannot meet the size budget as planned and the plan never says so (L395, L583 vs L448-L460).** Piper medium voices are, from memory and unverified here, roughly 60 MB as ONNX. Row 14 requires under 30 MB. The plan's only size lever is quantisation, which is not in Plan B. Plan B's expected size is never stated.

16. **Piper's Plan B data format is missing key facts (L455-L456, L387 vs guide L152-L168).** The guide requires `--data.num_symbols` (default 256) or `--data.phonemes_path` to put the id map into the config. It also specifies ids as space-separated integers. The plan says "map our symbols onto the checkpoint's id table" with no procedure and no checkpoint named (L453 "UNVERIFIED which ones exist"). Also, the one-token utterances depend on MAS alignment (L448, L727), which is unverified, and E0 has no defined outcome if MAS fails.

17. **M0 install step omits what Piper's guide requires (L605 vs guide L6-L32).** The guide needs system packages `build-essential`, `cmake`, `ninja-build`; a venv; `pip install -e '.[train]'`; `./build_monotonic_align.sh`; and for a dev build `python3 setup.py build_ext --inplace`. L605 gives only the clone and the script, and does not pin a commit.

18. **Loudness target is invalid for short clips (L35, L533, L323).** LUFS integrated loudness (ITU-R BS.1770) uses 400 ms gated blocks. Stops of 0.4-0.5 s, and h at 0.35 s, are at or below one block, so the reading is unstable or undefined. "-18 LUFS" is also attributed to "our existing light-processing recipe", which I could not locate. The 10 ms fades (L35) are unlabelled.

19. **The browser recorder cannot meet the format rule as written (L153, L182, L184-L187).** A browser `getUserMedia` stream applies echo cancellation, noise suppression and automatic gain by default. The plan says "no processing", but names no constraint. It also does not say how a browser writes 24-bit WAV. M0's pass test ("saves a correctly named 48 kHz WAV", L612) does not check bit depth or processing.

20. **ReadingCraft may reach the training data through the speaker (L156 vs L123, L280).** L156 allows a speaker to hear ReadingCraft on headphones before each take, "internal use". Imitating a copyrighted recording and then training on the imitation carries the copyrighted expression into the training set. L123 and L280 forbid training on ReadingCraft, but do not cover this route.

21. **Consent and child-safety gaps (L145, L143, L587, L713).**
   - L145 refers to a legal check of the consent wording "(section 10)". Section 10 (L722-L754) has no such row.
   - No procedure for withdrawal: L145 promises "right to withdraw future use", but says nothing about deleting clips or retraining without them.
   - L323 offers CC BY 4.0 release of a named teacher's voice with no further consent step.
   - M10 and row 18 require a "3-child playtest" with no parental consent, safeguarding or data-handling steps. Row 18 points to an "existing plan" that is not in the repo.

22. **Block C has no named source (L164).** "Public-domain or CC0 sentences" names no corpus or list. Recording speakers reading unnamed text cannot be licence-checked.

23. **LibriTTS-R is used before its licence is resolved (L265, L639).** The plan flags a CC BY-NC-ND conflict and says resolve in M0. M3 (L639) then pulls a 100 h subset with no explicit gate on that resolution.

24. **Checkpoint licence is inherited and unresolved (L779, L460).** A fine-tune carries the training data's terms. The plan does not say what to do if a medium checkpoint's data is non-commercial. The plan does note "UNVERIFIED".

25. **The wav2vec2 model is unnamed and unverified (L541, L547, L607).** Research 03 L85 says the model id is "UNVERIFIED id from memory". The phone recogniser for gate 11 is never chosen (L542), and M0 step 7 (L607) says "measure its top-1" without naming it.

26. **Gate calibration has no method (L608, L522-L528).** Calibrate on the accepted clips, but no objective, no threshold rule and no output format. The gates table lists starting values, but how to move them is undefined.

27. **Unlabelled or unsourced numbers.**
   - "about 80 h validated, about 500 speakers" for Common Voice Urdu (L697). I searched research 01 and 03 for "80 h" and "500 speak" and found nothing.
   - "about 30 min of recording time" for takes 1-5 (L482), not labelled as a guess.
   - "-18 LUFS" and "10 ms fades" (L35).
   - "about 1 day of processing" is labelled; "about 15 min of listening per listener" is labelled.

28. **Speed and "sounds the same" are not measurable as written (L397-L398, L682, row 15).** RTF is not defined (which input, threads, warm-up, device). "ONNX output sounds the same as PyTorch on a 10-item blind check" has no metric. The "total download including runtime" is measured (L680) but has no budget.

29. **Several owners are undefined (L614, L644, L684, L692, L708).** "Ask someone" for the GPL question (L614). The US speaker and male speaker are "find" tasks (L644). The Android device is "pick and lend" (L684). The VC licence check (L692) has no owner. The Urdu teacher and second Urdu listener (L708) have no owner.

30. **Broken cross-references and placeholders (L145, L35, L587, L225).** "Section 10" (L145) has no matching row. "Our existing light-processing recipe" (L35) is not located. "The existing plan" (L587) is outside the repo. `recorded_at: "2026-12-.."` (L225) is a placeholder.

31. **Blocks A and B have unstated counts.** The ladder file (L174, L190) yields 3 clips, so "12 takes per sound" becomes 14 clips for continuants. The "1 longer (1.0 s, training only)" take (L174) teaches a length the plan calls wrong (L106, L809 item 3). Plan B has no duration input to separate it out.

32. **M10 release mechanics are missing (L710-L716).** It says "Sound Garden or Phonics Studio" with no repo, no release command, no hashing tool and no model-card template.

33. **Minor path and base issues.** Night-run takes (L125) and the review tool (L129) name `phonics-studio-local/...` without the `sound-garden-refs/` base. The existing `voices/uk` folder does exist under that base.

## Per-milestone answer: could I start right now?

- **M0 (set up, licences, gates): partly.** I could create the skeleton (L602 step 1), check spark (step 2), and read the licences if I had URLs (none given in PLAN.md). Blocked by: finding 2 (circular calibration), 3 (AK2 content), 25-26 (recogniser and calibration method), 17 (install steps, no commit pin), 29 (owner for the GPL question "ask someone").
- **M1 (record spk01, Plan 0): no.** Blocked by: no written consent form (L145, finding 21); no microphone (L624); no prompt-card text; no source for Block C sentences (finding 22); browser recording constraints (finding 19); no rule for a sound with zero Correct takes after R01; no Plan 0 export spec (bit rate, format, shipping location); Block B style not decided (finding 11).
- **M2 (E0): no.** Blocked by: arm P has no joined-speech source (L490); arm D has no named FastSpeech2 code (L492); no named HiFi-GAN checkpoint or its licence (L780); no kNN-VC or Seed-VC code (L786); Piper id mapping (finding 16); MAS fallback (finding 16); the second listener (finding 6); spark steps-per-second definition (L495); E0 item count (finding 10); pass rule (finding 6); the "1-2 days" effort for three arms, including pretraining, is not credible (finding 5).
- **M3 (full English dataset): no.** Blocked by: no US or male speaker identified (L644); no consent forms; corpora URLs and sizes not given; no disk check on spark; MFA commands and dictionary not named (L775 "not found"); "context_cut" method undefined (L239, L640); "spot-check 100 alignments" has no pass rule; the forbidden-source checker is not written (L642).
- **M4 (Plan A or B UK model): no.** Blocked by: finding 1 (no code, no hyperparameters, no runnable Piper command); the learning-curve metric is undefined (L650); M4 threshold conflict (finding 8); second listener for R04 undefined (L654).
- **M5 (US voice, accent switch): no.** Blocked by: depends on M3 data; accent-embedding training config undefined (L660); US-trained listener not named (L664); "UK results unchanged" has no measure (L662).
- **M6 (blending): no.** Blocked by: blend style undecided (finding 11); 10 new blend words not named (finding 12); "enough joined speech" has no threshold (L670); `eval/sets/blend20.json` not specified.
- **M7 (on-device, speed, size): no.** Blocked by: no device (L684); browser vs native undecided; RTF protocol undefined (finding 28); "sounds the same" has no metric (L682); no runtime size budget (L680); int8 trigger "over budget" has no number.
- **M8 (voice conversion, only if E0 arm V passed): conditional.** Blocked by: VC tool not chosen; licence unknown (L786, L692); the bar is 46/46 per voice (L691) while E0 passed at 10/12 (L501). The plan does not reconcile those two bars.
- **M9 (Urdu): no.** Blocked by: Urdu teacher not found (L708); Urdu sound rules not written (L700); MFA Urdu dictionary not found (L775); the 80 h / 500 speaker figures are unsourced (finding 27); the 36 clip rights are unknown; the Urdu teacher's recording and the second listener have no owner.
- **M10 (release v1): no.** Blocked by: child playtest protocol missing (finding 21); model-card template absent; hashing tool absent; release target and mechanism unnamed (finding 32).

## Verdict

**Is PLAN.md as executable as the Piper guide, a stranger training a voice with no questions asked? NO.**

Single biggest remaining gap: **neither model can be trained from the plan.** Plan B's command is elided with `...` and omits the required flags, the epoch count and the id-map setup (L450-L458). Plan A has no code, losses, hyperparameters or data loader, only script names (L434-L442, L403-L418). Every milestone from M2 onward depends on one of these.

## Licence summary (for the record)

- Blocking, flagged by the plan: LibriTTS-R CC BY-NC-ND conflict (L265, L769); Piper GPL-3.0 and checkpoint terms (L460, L779); MFA dictionaries (L775); VC and synthetic-model terms (L786, L750); PHOIBLE CC BY-SA on phone lists (L776); Urdu corpora (L790).
- Not flagged, must be: ReadingCraft played to speakers as a reference (finding 20); Block C source unnamed (finding 22); AK2 training consent (L120, L749); withdrawal path (finding 21); open-release of a named teacher's voice (L323).
- Child playtest without consent or safeguarding steps (finding 21).

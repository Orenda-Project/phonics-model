---
license: cc-by-nc-4.0
language: en
tags: [phonics, pronunciation, onnx, speech, research-preview]
---

# Phonics listener, clean-data build (DRAFT, not published)

Status: draft written 2026-12-21. The model is not uploaded anywhere and is not deployed; Kamal decides. This draft text sits in the project's GitHub repo, which is public. No model weights are in that repo.

**What it is.** A 3 MB ONNX model. You give it one short clip (16 kHz, mono) and the phonics sound that was asked for (one of 47 English sounds). It answers `correct`, `not sure` or `wrong`.

**Why this build exists.** The earlier listener (td5b) was trained partly on children's speech, on clips with unclear licences and on clips with all rights reserved. This build is trained only on sources whose licence allows a public model. It is much weaker than td5b. **It fails on short vowels (it accepts 0 of 62 correct short-i clips and 0 of 62 short-u clips in the test set), and 14 of the 47 sounds have no checked isolated example in its data.** The numbers are below.

**Research preview. Non-commercial (CC BY-NC 4.0).** Every score below is a machine score. Nobody has checked this model by ear. It has never been tested on a real phone microphone with real learners. Do not use `wrong` to tell a child they are wrong without a person in the loop.

## Training data (complete list)

The list is enforced in code: `round2/clean_allowlist.json` plus `listener_v9/scripts/allowlist.py`. A row from any other source stops the training run. Each run writes a manifest with its row counts by source and the hash of its weights; the package builder refuses a model whose chain lacks one.

| Source | Licence | Who speaks | Rows used | Used for |
|---|---|---|---|---|
| CSTR VCTK Corpus 0.92, phone cut-outs made by this project | CC BY 4.0 | adults, 49 speakers for training | 25,113 cut-outs | isolated-sound positives; pseudo-label positives; added-vowel, letter-name and artefact negatives built from them |
| Common Phone, English part (from Mozilla Common Voice) | CC0 1.0 | adults; every row in the "teens" age bracket removed (29,957 rows) | 138,472 phone cuts | teacher stage 1 and replay |
| L2-ARCTIC | CC BY-NC 4.0 (**non-commercial**) | non-native adult speakers, 15 used | 17,506 phone cuts | teacher stage 1 and replay |
| Signal processing made by this project (noise, reverb, band-limit, mu-law codec, clipping, time-stretch, pitch shift) | project-made | none | — | augmentation of the rows above |

Pretrained models: the teacher starts from `facebook/wav2vec2-xlsr-53-espeak-cv-ft` (Apache-2.0). The 3 MB student starts from random weights and learns from the teacher. A second pretrained model, `facebook/wav2vec2-lv-60-espeak-cv-ft` (Apache-2.0), was used earlier to time-align the VCTK sentences, so it decided where each cut-out starts and ends. It is not yet written in the allow-list file's model list.

Validation data (thresholds and model choice): 10 further VCTK speakers (CC BY 4.0, adults), kept out of every training list.

Attribution (CC BY 4.0): Yamagishi, Veaux, MacDonald, "CSTR VCTK Corpus", University of Edinburgh, version 0.92. L2-ARCTIC: Zhao et al., Interspeech 2018. Common Phone: Klumpp et al., 2022.

### Decisions on non-commercial sets

- **L2-ARCTIC: included.** Its licence is CC BY-NC 4.0, the same terms as this release. This is the reason the model cannot be used commercially.
- **Hindi-speaker letter names: excluded.** CC BY-NC-SA; the share-alike term does not fit a CC BY-NC 4.0 release.

### Not used

No child speech of any kind: no early-literacy screening set, no NNCES, no speechocean762 (dropped completely, adults too, because its two licence statements disagree and it counts speakers of 16 and over as adults), no Hillenbrand, no Common Phone "teens" rows. No ReadingCraft clips. No Taleemabad teacher recordings. No Chaski. No web-collected or GitHub phonics audio. No YouTube audio. No Piper or other TTS clips. No voice conversions. No weights from any earlier listener.

## Results

One scorer for every model: `listener_v9/scripts/analyze_clean.py`. Thresholds are fitted on the validation speakers only and then applied to the test set T2 unchanged. "Oracle" means the threshold was picked on T2 itself; it is an upper bound, shown for comparison only.

The test sets hold data that the training rule forbids. They are used for testing only, never for training or thresholds:

- **T2**: Hillenbrand test speakers (adults and children), Chaski phone clips (unclear licence), Hindi-speaker letter names, and T1c.
- **T1c** (inside T2): web-collected phonics clips of 2 adult speakers; its wrong clips include Piper TTS letter names.
- **g3**: a subset of T2's phone clips that a phone recogniser confirms as clean, plus phone-processed clips of NNCES children.

| | Clean student `cls2` (this model) | td5b, thresholds from the same validation speakers | td5b, its own packaged thresholds |
|---|---|---|---|
| T2 accept, all 1037 correct clips | 27.7 [22.7–32.3] | 73.6 | 70.3 |
| T2 accept, 897 clips (without 140 Chaski clips that carry a real added vowel) | 32.0 [28.0–35.9] | 84.8 | 81.3 |
| T2 accept, 855 clips (also without the voice-converted stratum) | 32.9 | 87.0 | 83.3 |
| T2 wrong accept (macro over wrong-clip types) | 4.5 | 8.0 | 6.4 |
| Real added-vowel ("muh") clips accepted, 140 clips, lower is better | 0.0 | 1.4 | 0.0 |
| T1c real isolated clips (2 adult speakers, 152 clips): accept / wrong accept | 39.5 / 6.6 | 54.6 / 8.0 | 53.3 / 8.7 |
| g3 clean phone set: accept, all / consonants | 38.0 / 29.3 | 67.3 / 52.2 | 59.0 / 55.1 |
| Child near-wrong accept on g3 (children's clips, test only), lower is better | 11.8 | 16.0 | 15.4 |
| Oracle T2 accept at 10% wrong accept, all / 897 | 44.6 / 51.5 | 78.1 / 90.2 | 78.1 / 90.2 |

Teacher of this model (`tfs`), same scorer: T2 accept 47.4 / 53.7 / 55.1, wrong accept 9.0, real-muh 7.1, oracle 51.2 / 58.1. The old teacher (tf5) had oracle 80.1 / 88.1.

### How to read these numbers

- **The clean model accepts far fewer correct clips than td5b.** It is strict: it lets fewer wrong clips through and rejects real added-vowel clips, but it also rejects most correct clips on T2.
- **Most of T2 is one corpus.** 696 of the 897 correct clips are Hillenbrand vowels (American speakers, held vowels, some children). td5b trained on other speakers of that corpus. The clean model has never heard it. Its teacher gets 0–3% of the American "hod", "hud" and "hawed" vowels right.
- **T2 is not a blind test for this build.** Two decisions were made after looking at T2 scores: a time-stretch step (tried, then dropped), and the decision to give the student a second training stage (`cls` was scored on T2 first; its low score is why `cls2` was trained). The pick of `cls2` over `cls` used the validation speakers only.
- **The validation speakers do not predict the field.** On them the model accepts about 64% of correct clips at 10% wrong accept; on T2 it accepts 27.7%. Wrong accept carries over; accept does not.

Other candidates on the same scorer, for the record: `cls` (the same student before its second stage) 26.4 / 30.5 / 31.3, wrong accept 4.5, oracle 41.0 / 47.4. The pick of `cls2` over `cls` followed a rule written down before `cls2` was scored: higher accept on the validation speakers at 10% wrong accept (63.8 against 60.1).

Brackets are 95% intervals from resampling T2 speakers. At the stricter 5% setting the clean model accepts 16.3% (all) and 18.8% (897) with 1.9% wrong accept.

## Known gaps

1. **No clean recordings of real isolated sounds.** Every isolated-sound example is a cut-out from a read sentence (0.1–0.2 s). There are no clean held sounds, no American-accent short vowels in useful number, and no real phone-microphone recordings, in training or in validation. This is the largest gap. It needs new recordings from consenting adults under a clear licence.
2. **Thresholds are calibrated on VCTK cut-outs only.** Expect them to be too strict on real clips.
3. **14 of the 47 sounds have no checked isolated example at all**, in training or in validation: w, qu, x, quiet th, short i, short o, short u, ar, or, er, ear, air, schwa, ure. For these the model learned only from phone cuts inside sentences and from machine-labelled cut-outs that its own teacher agreed with (qu, x and ure have not even those). Their validation clips are machine-labelled too, so their thresholds and the pick of `cls2` rest partly on unchecked labels. For w, an earlier ear check of 3 cut-outs found all 3 wrong. The 313 cut-outs that could fill part of this hole were left out because the old model had chosen them; if a person confirms them by ear they can come back.
   **Result: the model fails on short vowels.** On T2's Hillenbrand vowels (62 clips each) it accepts short i 0, short u 0, short a 2, aw 2, short o 4, long oo 4 (of 64), short e 5, short oo 31, long a 39 (of 60), er 44, long o 50 (of 60), long e 52. td5b accepts 52 to 61 of each. Until this is fixed, an app should not show `correct` / `wrong` from this model for short vowels or for the 14 sounds above.
4. **The student is still below its teacher** (oracle 44.6 against 51.2) after two stages and 15,000 steps. td5b had five student stages behind it. More stages may close part of that gap, not the gap to td5b.
5. **Children.** No child speech was used, so nothing is known about children's voices beyond the test numbers above. The "pitch-raised" training copies are adult speech resampled; they are not child recordings.

## Things a reader should know about the data

- Ages: VCTK lists adult speakers. Common Voice age brackets are self-reported. The L2-ARCTIC page does not state ages; we treat its speakers as adults from the corpus description, not from per-speaker records.
- The pretraining data of the xlsr encoder (Common Voice, BABEL, MLS) was not audited by us. Common Voice includes speakers in the "teens" bracket.
- 313 VCTK cut-outs were once selected with the help of the old teacher. They are not used as approved examples in this build; they are ordinary candidates again and the clean teacher decides. The other approved cut-outs were chosen by signal checks and, for 1,674 of them, by Kamal's ear check of their sound class; 2,419 were checked by machine only.
- Licences are as stated on the dataset pages (checked 2026-12-21 for Common Phone, L2-ARCTIC and the xlsr model; the VCTK page did not load that day). This is not legal advice.

## How it was trained

Teacher: xlsr encoder, stage 1 on Common Phone + L2-ARCTIC phone cuts (1000 steps, `s1clean`), then two 800-step stages on the clean mixture (`c5s`, `tfs`), then a verifier head. Student: 3 MB network from random weights, 7000 steps (`cls`) plus 8000 steps (`cls2`), learning from the teacher. Added-vowel negatives are built from VCTK cut-outs only (a consonant cut-out plus a lengthened VCTK vowel). Letter-name negatives are spliced from VCTK cut-outs. All scripts: `round2/listener_v9/scripts/` (`ds_clean.py`, `train_s1_clean.py`, `train_teacher11.py`, `verify_clean.py`, `train_tiny11.py`, `clean_chain.sh`). Unit test: `test_clean_allowlist.py` (fails if a child row, a ReadingCraft or teacher row, or any unlisted source can enter a clean build).

## Files

`listener_v7_tiny_3mb.onnx`, `thresholds.json` (its own thresholds, fitted on the validation speakers), `sids.json`, `tiny_info.json`, `scorer.py`, `listener_v4_features.py`, `example.py`, `CLEAN_SOURCES.json` (the allow-list and the manifest of every run in the chain).

Inputs: `logmel` [1, 1, 64, T] and `sid` (int64). Outputs: `logprobs` [1, 48], `pcorrect` [1]. Same interface as the earlier listeners.

Package checksums (md5): onnx `11c8346402cafaf660936074b38ed05b`, thresholds `29844dd2567248f9bd139909888bd770`.

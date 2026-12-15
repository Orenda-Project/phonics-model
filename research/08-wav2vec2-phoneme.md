# Wav2Vec2Phoneme (espeak-cv-ft) and the zero-shot phoneme paper: did we use it, is it useful

Date 2026-12-15. Read-only review for Kamal. Nothing was run or trained.

## What the pages say (fetched today)
- Transformers doc: same architecture as wav2vec2, CTC output, decoded with `Wav2Vec2PhonemeCTCTokenizer`; text to phones goes through the `phonemizer` package with the espeak backend. Output is a phone string, no words.
- Paper 2109.11680 (Xu, Baevski, Auli): fine-tunes XLSR-53 on Common Voice (26 training languages), maps phones to unseen languages by articulatory features. Average phone error rate on Common Voice 22.2 with a phone n-gram LM. Authors list limits: error above 20 on average, 6 to 45 per language, tonal languages hard, results depend on the phonemizer, decoding needs a lexicon and phone LM.
- Model cards `facebook/wav2vec2-lv-60-espeak-cv-ft` and `facebook/wav2vec2-xlsr-53-espeak-cv-ft`: both Apache-2.0, 16 kHz, fine-tuned on Common Voice. Cards give no parameter count; large wav2vec2 is about 300 M (not on the card). No evaluation section.

## 1. Did we already use it? Yes, in four ways; never as a zero-shot judge of isolated sounds
- Listener backbone, fine-tuned: `round2/listener_v4/scripts/model.py` loads both checkpoints (keys `lv60`, `xlsr`). Round 1, `round2/listener_v4/RESULTS.md`: lv60 T1 top-1 47%, accept-correct 56% (14% wrong); xlsr 50%, 50% (13%); best base encoders hubert 44%, wavlm 46%. xlsr final (round 3): T1 top-1 51%, 55% accepted at 18% wrong, held-out children 51%.
- Teacher: the v6/v8 big teacher is XLSR-300M initialised from the xlsr espeak model (`listener_v6/scripts/train6.py`, `make_export6.py`). v8: T1c 70 accepted / 5 wrong, phone-sim 51/7, children (NNCES) 73/11 (`round2/HF_README_2026-12-15.md`, `listener_v8/RESULTS.md`). Tiny model distilled from it: T1 top-1 32%.
- Harvest cue and segmenter: `harvest/s4_segment.py` and `s6_label.py` run lv60 greedy CTC on video audio (cue P: phone string contains the sound). No accuracy number found for this cue. UNVERIFIED whether one was written down.
- Voice-conversion check: `vcreview/REPORT.md`, lv60 posteriors with DTW. Own source was the closest of 70 sources for only 22 to 30 clips; top 5 for 45 to 46. Weak.
- Never done: the raw espeak CTC output scored on isolated sounds. PLAN gate 11 and `webharvest/scripts/eval/gates.py` say "not run". The earlier sister-repo spike (58% of 43) used HuBERT phone CTC and XLS-R TIMIT, not these models (sound-garden `plan/falou-gauntlet/spike-listening/REPORT.md`).

## 2. Useful now?
(a) Backbone or teacher: already done; the fine-tuned head beat base encoders by 1 to 6 points and the plateau stayed near 50%. Nothing new. Teacher is about 300 M, cannot ship.
(b) Aligning VCTK or LibriTTS-R for speaker pretraining: mildly new. The CTC model gives phone strings and frame spikes, but CTC spikes are not segment boundaries, and Montreal Forced Aligner was not installed (`ENV.md`). Expected gain small; MFA or text plus espeak ids already works for Piper (`PLAN.md` Block B). Cost: hours on GPU. Catch: espeak symbols need a map to our 47 ids.
(c) Checker for speaker output: the only new idea. Our verifier gave about 20% against Kamal's ear 29 of 47, so it under-counts. The espeak model was never tried there. Catch: trained on read sentences, near-blind on bare sounds per our own notes (`PLAN.md` line 947, UNVERIFIED as a measurement); schwa and short vowels are the sounds we already miss.
(d) Urdu later: the paper's mapping idea is real, but its Urdu results are UNVERIFIED (not read), and we hold no isolated Urdu data. Defer.
Licences: weights Apache-2.0 (cards). espeak-ng is GPL; fine for offline phonemising, not shipped (`research/05-licences.md`). Common Voice terms for Common Phone: no speaker re-identification; Common Voice licence itself UNVERIFIED.

## 3. One experiment
CPU only, about 1 hour: decode the 47 speaker clips with lv60 (no training), take the log posterior of the intended espeak symbol(s), and compare with Kamal's 29 correct / 18 wrong ear labels. Success: AUC at least 0.85, or at least 24 of 29 correct accepted with at most 3 of 18 wrong accepted. If AUC is under 0.7, skip the model for this use for good. Everything else here: nothing new, skip.

## Result of the experiment (2026-12-15)
Run on spark, CPU, one job, nice 10. Script and rows: `~/kamal/phonics-model/exp_w2v_espeak/` (`run.py`, `rows.json`, `analyse.py`; not committed). Clips: `page_r9b/{ref,x4,pub}/<sound>.wav`, 47 each. Labels: Kamal's ear review `reviews/speaker_r9b_ear_review_2026-12-15.md` (29 correct, 18 wrong, same for A = x4 and B = pub). Reference clips count as correct.

How espeak was scored: lv60 CTC on the whole clip; target = espeak symbol from `inventory/en.tsv` mapped to the model vocabulary (qu = k,w and x = k,s as sequences; long-o, r-ar, r-or, r-er, r-ear, r-air, r-ure with alternative spellings, best alternative kept). S1 = log P(target sequence) by CTC forced likelihood; S2 = S1 minus the best free path (comparable across sounds). Verifier = v6 listener (`export/listener_v6.pt`) p(correct).

| checker | AUC A+B | AUC A | AUC B | A: correct accepted / wrong accepted at best threshold with at most 3 of 18 wrong | reference clips accepted |
|---|---|---|---|---|
| espeak S1 | 0.58 | 0.59 | 0.59 | 13 / 29, 3 / 18 | 35 / 47 |
| espeak S2 | 0.59 | 0.60 | 0.59 | 10 / 29, 3 / 18 | 26 / 47 |
| v6 verifier | 0.83 | 0.87 | 0.80 | 24 / 29, 3 / 18 | 43 / 47 |

Thresholds are the best on these same 47 labels, so all three rows are optimistic. v6 at its published thresholds (0.698 / 0.793) accepts 14 / 29 (1 wrong) and 12 / 29 (0 wrong); references 38 and 33 of 47. So the "about 20%" is the threshold being too strict for this voice, not a ranking failure: v6 ranks correct above wrong fairly well (AUC 0.83).

Verdict against the thresholds set before running (AUC at least 0.85, or at least 24 of 29 with at most 3 of 18 wrong; skip if AUC under 0.7): espeak fails clearly (AUC 0.58 to 0.59, under 0.7; it also accepts only 26 to 35 of 47 human references). Skip the wav2vec2 espeak model as a checker for the speaker. The v6 verifier with a threshold re-calibrated on this review reaches 24 / 29 at 3 / 18 wrong (A), which meets the second bar on A, but the threshold was fitted on these labels, so it needs a held-out check. Caveats: one voice, 47 sounds, ear labels from one listener, alternative-symbol choice made by me.

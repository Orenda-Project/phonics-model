# Listener v4 results

Tier = research, internal only. **Nobody has listened to anything in this task.** Numbers are small-set guides, intervals next to them.

## Short answer
- Learning each sound first from 5,208 real speakers (229k cut phones), then adapting to isolated clips, helped but did **not** reach the goal. **T1 (102 real isolated clips, 3 unseen speakers): top-1 51% (95% interval 41 to 62), top-3 75%, against v3 35% / 53%.** The stop rule (T1 top-1 80% and 85% accept-correct) was not met; the plateau after 3 rounds was about 50% whatever I changed.
- Verification, thresholds set only on a separate validation pool: accepts **55% of correct T1 clips at 10% wrong-accept target** and **41% at the 5% target** (v3: 61% / 53% honest, 55% / 47% tuned on test). The wrong clips actually accepted on T3 were 18% and 7%, so the 10% threshold missed its target (Jugnu clips 50% accepted, letter names 15%). Tuned on the test clips themselves (v3's optimistic way): 46% at 10%, 32% at 5%. So verification is **not better than v3**; top-1/top-3 are.
- **Held-out children** (speechocean762, 16 children never trained on, 4,854 phones cut from words, faded to isolated-like): top-1 51%, top-3 76%; accepts 51% of correct at 5% of near-miss wrong. Adults (same corpus) 49%, Common Phone speakers 41%. These are phones cut from reading aloud by Mandarin-L1 children, not isolated sounds said into our app.
- Tiny model (ONNX 1.15 MB, 288k parameters): T1 top-1 32%, top-3 63%, accept-correct 56% at 14% wrong; 0.7 ms per clip on one CPU thread plus 0.25 ms numpy features.
- Real-only versus real + converted (stage 2): T1 top-1 50% vs 51% (no difference); on the held-out real clips of small website speakers (VAL, 80 clips) 38% vs 65%, so converted and extra voices (1,589 from the voices builder, 679 earlier) help there. One run each; intervals about +-10 points.

## What was reused
Sound-checker project (`~/kamal/sound-garden-listen`): speechocean762 audio and metadata (`data/prep`), its HuBERT phone-CTC alignments (`results/phone_hubert-en.jsonl`) used to cut phones, and its finding that child phones cut from words are learnable (68.6% top-1 of 43 sounds on official test children with a HuBERT-large model). Its checkpoints were not reused (different 43-key sound set). v3 sets T1/T2/T3 (`round2/listener/splits.json`) are used unchanged and never trained on.

## Data (stage 1: real speech cut into phones, our 47 sound ids)
| corpus | licence | segments train/val/test | speakers train/val/test | children |
|---|---|---|---|---|
| Common Phone English (zenodo 5846137, HF mirror) | CC0 (+ Common Voice terms: no speaker re-identification) | 168k / 27k / 61k | 5,021 / 377 / 863 | none (teens and up) |
| speechocean762 (Mandarin-L1 English readers, 250 speakers) | licence note in research/05-licences.md (OpenSLR CC BY 4.0 vs HF Apache-2.0; internal research) | 61k / 9k / 12k | 187 / 27 / 36 | 122 children (94 / 12 / 16), 29k / 3.5k / 4.9k segments |
Total train: 229,703 segments from 5,208 speakers. Per speaker per sound capped (12 and 30), per sound capped at 6,000. Only phones the experts scored 1.8 or more are kept. Each segment keeps 0.1 s of real context; "isolated-like" versions fade the neighbours out (and, for held sounds, stretch them 1.3 to 3.5x; for stops keep a short vowel tail). r-or has no Common Phone data (British ɔː is the same vowel as aw-au); qu, x and r-vowels are sequences (k+w, k+s, AA+R...). Accents: Common Phone is British-style, speechocean is Mandarin-L1: neither is Pakistani English.
Stage 2: isolated clips from `round2/data` (train split only): 122 real (VAL fold of 80 real clips held out for thresholds), 679 converted (drift-flagged out, weight 0.25), 73 negatives. `round2/voices/manifest.jsonl` did not exist: not included.

## Rounds (one table; every run: stage 1 on cut phones, then stage 2 on isolated clips with stage-1 replay)
| round | what changed | T1 top-1 / top-3 | accept-correct @10% (wrong accepted) | child phones top-1 | biggest gap named, next fix |
|---|---|---|---|---|---|
| 0 (v3) | frozen HuBERT + head, 202 real clips | 35% / 53% | 61% (13%) | not measured | few real speakers |
| 1 | 4 encoders fine-tuned (hubert, wavlm, lv60, xlsr; large ones fewer steps) | 44 to 50% / 69 to 73% | 50 to 62% (13 to 22%) | 44 to 49% | xlsr best; short vowels and schwa never right on T1; more stage-1 steps? |
| 2 | stage 1 continued 1,200 (xlsr) / 1,500 (wavlm) steps | xlsr 51% / 74%, wavlm 45% / 78% | 58% (18%), 52% (16%) | 52%, 49% | more stage 1 does not help (held-out phones 39 to 42%); stage 2 is the limit |
| 3 | stage 2 heavy (1,000 steps, real clips 45% of batches) | xlsr 51% / 75%, wavlm 49% / 72% | 55% (18%), 54% (20%) | 51%, 48% | plateau ~50%; ensembling all six models did not help either (49%) |
| 3c | ablation: no converted data in stage 2 | 50% / 69% | 54% (13%) | 51% | |
Stopped after 3 rounds because of the plateau and time (about 5 h of wall-clock with the GPU shared, 1.4 to 4 s per step). Final big model = round 3 xlsr (best validation on the held-out real clips and phones; chosen on validation, not T1).

## Round-by-round numbers (full table)
Thresholds come only from the validation pool (val negatives, near-misses from the held-out real validation clips, near-misses made from held-out validation speakers' phones). AW = accepted wrong on T3 (168 clips: 84 letter names, 18 added vowels, 12 Jugnu, 54 near-miss).
| model | T1 top-1 (95% int.) | T1 top-3 | T1 accept-correct @10% (accept-wrong T3) | @5% | T2 top-1 (11) | VAL real top-1 | held-out phones iso top-1/top-3 | held-out CHILD phones iso top-1/top-3 | child accept-correct@10 (near-miss accepted) | child ctx top-1 | CP-speaker iso top-1 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| r1_hubert final | 44% (34 to 55) | 70% | 58% (21%) | 48% (10%) | 64% | 52% | 38%/62% | 48%/75% | 67% (13%) | 58% | 37% |
| r1_wavlm final | 46% (36 to 56) | 73% | 62% (22%) | 51% (16%) | 64% | 46% | 37%/59% | 46%/72% | 61% (11%) | 57% | 36% |
| r1_lv60 final | 47% (37 to 57) | 69% | 56% (14%) | 43% (10%) | 55% | 55% | 36%/60% | 44%/70% | 43% (5%) | 49% | 35% |
| r1_xlsr final | 50% (40 to 60) | 71% | 50% (13%) | 41% (7%) | 45% | 55% | 37%/59% | 49%/72% | 49% (6%) | 54% | 35% |
| r2_xlsr final | 51% (40 to 61) | 74% | 58% (18%) | 43% (9%) | 45% | 59% | 44%/66% | 52%/77% | 55% (7%) | 57% | 42% |
| r2_wavlm final | 45% (35 to 56) | 78% | 52% (16%) | 49% (12%) | 45% | 55% | 40%/63% | 49%/75% | 58% (8%) | 60% | 38% |
| r3_wavlm_s2heavy final | 49% (38 to 59) | 72% | 54% (20%) | 49% (14%) | 36% | 65% | 37%/61% | 48%/75% | 63% (11%) | 60% | 35% |
| r3_xlsr_s2heavy final | 51% (41 to 62) | 75% | 55% (18%) | 41% (7%) | 73% | 65% | 42%/66% | 51%/76% | 51% (5%) | 56% | 41% |
| r3_xlsr_realonly final | 50% (40 to 61) | 69% | 54% (13%) | 45% (7%) | 73% | 38% | 42%/65% | 51%/76% | 58% (8%) | 56% | 41% |
| tiny_r2 | 32% (24 to 42) | 63% | 56% (14%) | 44% (11%) | 0% | 22% | 32%/57% | 34%/64% | 53% (17%) | 33% | 30% |


(Rows r1_* = round 1, trained 800 to 1,500 + 300 to 500 steps; the tiny row is the distilled model. T2 has 11 clips: read as noise. The tiny row's T2 top-1 0% is 0 of 11.)

## Final numbers, big model (round 3 xlsr) versus v3
| | v3 | v4 big | v4 tiny |
|---|---|---|---|
| T1 top-1 (95%) | 35% (25 to 45) | 51% (41 to 62) | 32% (24 to 42) |
| T1 top-3 | 53% | 75% | 63% |
| accept-correct at 10% target (honest thresholds), wrong accepted on T3 | 61%, 13% | 55%, 18% | 56%, 14% |
| accept-correct at 5% target, wrong accepted | 53%, 8% | 41%, 7% | 44%, 11% |
| tuned on T1+T3 (optimistic) 10% / 5% | 55% / 47% | 46% / 32% | 37% / 28% |
| held-out children, isolated-like phones, top-1 / top-3 | - | 51% / 76% | 34% / 64% |
| held-out children, phones with 60 ms context | - | 56% / 79% | 33% / 62% |
| held-out Common Phone speakers (839, adults), isolated-like | - | 41% / 63% | 30% / 55% |
Wrong accepted by type at the 10% threshold (big): added vowel 11%, letter name 15%, near-miss 17%, Jugnu 50%.
Worst confusions left. T1 (true -> heard, count): digraph-ng -> cons-n 2, cons-y -> long-e 2, then single cases among short-o / aw-au / r-or / short-u. Held-out children (isolated-like phones): schwa -> short-o 75, t -> ch 46, schwa -> short-u 44, schwa -> long-o 37, z -> s 36, t -> d 36, schwa -> short-oo 36, short-e -> short-a 30. Sounds never right on T1 (2 clips each): aw-au, cons-y, digraph-ng, th (quiet), extra-qu, r-er, schwa, short-o, short-u. T1 has only about 2 clips per sound, so per-sound numbers are very rough.
The older v3 confusion m/n, d/g, k/t, y/long-e: cons-y/long-e is still there; m/n and d/g no longer show on T1 (but still in the tiny model and in children's phones: n/ng, d/g in the tiny model).

## Tiny model (distilled from the round-2 xlsr model, 6,000 steps, on all data: cut phones 78%, real isolated 12%, converted 6%, negatives 4% of each batch, soft targets at temperature 2)
- 288k parameters, ONNX 1.15 MB (opset 13; ops: Conv, Relu, ReduceMean, ReduceMax, Concat, Gemm, LogSoftmax; dynamic time axis; parity with PyTorch 1e-6).
- Speed on spark, one CPU thread (box busy, rough): 0.70 ms model + 0.25 ms numpy features per clip. Not tested on a phone or in a browser.
- Accuracy drop against the big model: T1 top-1 51% -> 32%, top-3 75% -> 63%, accept-correct at 10% about the same (55% -> 56%) but at more wrong accepted (14% vs 18% differing thresholds; near-miss rate on held-out phones 14% vs 4%). It is much worse at telling near sounds apart. Teacher was the round-2 model, not the round-3 one (round 3 finished later and is the same within noise).
- Input: ONNX `logmel` [1, 1, 64, T], T = 98 (1.0 s window; always send 98). Features: `export/listener_v4_features.py` (numpy only: peak normalise, trim -40 dB, zero mean / unit variance, cut or centre in 1.0 s, 25 ms Hann frames every 10 ms, 512-point FFT power, 64 HTK mel filters 50 to 8000 Hz, ln(x + 1e-6), subtract band means). Output `logprobs` [1, 48]: 47 sounds in `sids.json` order + 'not a clean sound'. `export/example.py` is the 10-line example (the clip must already be 16 kHz mono); thresholds in `export/tiny_thresholds.json` (keys "0.1", "0.05").

## Scorer for the speaker builders
`round2/listener_v4/scorer.py`: `from scorer import load_scorer; m = load_scorer('export/listener_v4.pt').cuda().eval(); lp = m(wave16k)` -> log-probs [B, 48] (class 47 = not a clean sound; sound order = `sids.json`, same as v3). Any length T: each clip is normalised, cut to 1.0 s around the loudest part or centred in 1.0 s, so padding in a batch no longer changes results. Parameters frozen, gradient reaches the waveform (checked). Scorer output matches the training-time model (max probability difference 0.023 because the weights are stored in fp16; top-1 agrees on all 102 T1 clips). `python score.py --clips <dir or manifest.jsonl> [--level 10|5] [--intended SID]` writes top-3, p(intended), verdict (correct / not sure). Weights (633 MB, xlsr-53 espeak, 315 M parameters) are on spark: `~/kamal/phonics-model/round2/listener_v4/export/listener_v4.pt`; they are not copied locally (size). Local `export/` holds the ONNX, features, example, thresholds and sids. This listener never trained on output of the speaker models.

## Limits (all of them)
- **Nobody has listened to anything.** Labels of cut phones come from corpus alignments (automatic, MFA / HuBERT-CTC): boundaries and some labels are wrong.
- **Still unknown: isolated sounds said by real young children into our app's microphone.** Children here are speechocean762 readers (6 to 15, Mandarin-L1) whose phones were cut out of words, not isolated sounds. T1 is 3 adult studio-like website speakers, 102 clips (interval about +-10 points).
- The 80% / 85% goals were not met; verification at 10% wrong-accept missed its target on T3 (18% accepted). The validation pool has few real negative types (40 negatives, 31 near-misses plus synthetic ones), so thresholds are weakly calibrated for letter names and TTS clips; Jugnu clips are accepted half the time.
- 1 run per setting, one seed; encoder differences are inside the noise. Large models got fewer steps in round 1.
- Accents: Common Phone English is British-style, speechocean is Mandarin-L1 English; neither is Pakistani English. Common Phone has no children and no r-or data (ɔː labelled aw-au); r-or, short-oo, schwa depend on accent labels, so schwa/short-u/short-o confusions are partly label noise.
- The 80 real clips of the small website speakers (VAL fold) were held out of training for thresholds, so stage 2 used 122 real clips (v3: 202).
- Common Phone audio is Common Voice read speech (CC0, no speaker re-identification attempted). speechocean762: licence conflict noted in research/05-licences.md; internal research only. Converted voices: round2/data (679) + round2/voices (1,589, train split, flags empty; never T1/T2 lineages).

## How to retrain
All on spark in `~/kamal/phonics-model/round2/listener_v4/` (python from `~/kamal/sound-garden-listen/venv`, `HF_HUB_OFFLINE=1`):
1. `scripts/dl_cp.sh` (Common Phone parquet from the Hugging Face mirror, 12 GB) then `python -I scripts/prep_cp.py data/cphf work/cp`; `python -I scripts/prep_so762.py work/so762`.
2. `python -I scripts/train.py --enc xlsr --name X --s1-steps 800 --s2-steps 300 --bs 32 --lr-enc 3e-5` (round 1 recipe); round 3: `--resume-s1 runs/r1_xlsr/stage1.pt --s1-steps 1200`, then `--init stage1.pt --s2-steps 1000 --mix 0.45,0.15,0.10,0.30`. The evaluation (T1, T2, T3, held-out speakers, children, thresholds) runs at the end and writes `runs/X/eval_final.json`.
3. `python -I scripts/train_tiny.py --teacher runs/X/final.pt --enc xlsr --name tinyX --steps 6000`, `scripts/export_tiny.py`, `scripts/make_export.py`. Tables: `scripts/report.py`. Data counts: `data_stats.json`.
4. Disk used on spark at the end: see the reply (Common Phone shards and intermediate checkpoints were deleted; `work/` packs 3.3 GB, runs 1.3 GB, export 0.6 GB, hf_home 1.2 GB are kept (6.4 GB total)).

---
# v5 (started 2026-12-12; work in `v5/`, written as it goes)

## v5.1 Error analysis of T1 (v4 round-3 xlsr; all 51 misses listed in `v5/T1_errors.md`)
T1 = 102 clips from 3 sites. v4 top-1 by site: **SoundScript (wh_g002) 3 of 25 right (12%), jbdowse phonetician (wh_j001, UK) 15 of 30 (50%), Read Naturally (wh_r001, US) 34 of 47 (72%).**
- **SoundScript is a label/content mismatch, not a model failure (very likely; not verified by ear).** Its misses are "bee"-like: b, d, p, t, v, g, k all heard as long-e or long-a, l/m/n as r-air, short vowels as the long vowel of the same letter (short-a -> long-a, short-i -> long-i, short-o -> long-o). That is what letter NAMES sound like. The model's "not a clean sound" probability averages 0.28 on these clips against 0.01 on the other sites, and the harvest ASR flagged **25 of 25** clips as "word or name heard" (12 of 30 for jbdowse, 23 of 47 for Read Naturally). The kit's own origin is unknown (harvest report: "may be synthetic"). Same in all 7 encoders of v4/v5: 4 to 20% on this source.
- **T1 without SoundScript (77 clips): top-1 64%, top-3 90%** (v4 round 3). With it: 51% / 75%. I report both; the source is not removed from T1 elsewhere. v3's 35% also included it.
- **jbdowse (UK) is a vowel-label mismatch.** Its misses are short-o <-> aw-au, r-ar -> short-o, r-or -> short-o, short-oo -> r-or, schwa -> short-a, r-er -> short-u: the British ɒ / ɔː / ɑː / ɜː / ʌ set mapped onto our ids (our r-ar, r-or have no r in British speech; ɔː is one vowel for both aw-au and r-or). Most of these are in the top 3. Stops without a vowel ("b", "d", "g" alone, 0.3 s) are also missed (b -> voiced th, d -> l, g -> n).
- **Read Naturally (US)** misses are the hard ones for everybody: aw-au -> r-ar, r-er -> r (cons-r), short-u/short-o -> r-ar, f -> th, th variants, ng -> n, y -> long-e (the same y/long-e as v3), schwa -> short-o.
- Training data side: Common Phone is British-style MFA labels (ɔː -> aw-au only, ɑː -> r-ar), speechocean762 uses American ARPAbet. So the two stage-1 corpora label the same vowels differently, which is the same mismatch the T1 UK site shows. **Do not read T1 top-1 as a clean accuracy: about a quarter of it is a source that may not be the sounds named, and another third is accent-dependent vowel labelling.**

## v5.3 Does the 15-voice data help? (same stage 1, 800-step stage 2, xlsr; one run per arm)
`round2/voices/manifest.jsonl`: 2,452 clips, only the 1,589 `train` rows used (863 `test` rows never touched). **Leak found: 748 of the 1,589 were converted from the speakers of my VAL fold (wh_g001, wh_n001/2, wh_w001-5), so the real validation clips of those speakers (VALreal) were effectively seen in other voices. This also contaminated the v4 round-2/3 models' VALreal numbers (59 to 65%) and the thresholds that use them.** Fixed in v5 (`VAL_SPK` in `scripts/evalsets.py`): extras from those speakers are dropped (841 left).
| arm | extra voices in stage 2 | batch share real / converted / neg / replay | T1 top-1 / top-3 | T1 without SoundScript top-1 / top-3 | VAL real (80 clips) | T2 top-1 (11) | held-out child phones top-1 |
|---|---|---|---|---|---|---|---|
| A | none (round-1 converted only) | .45/.15/.10/.30 | 50% / 68% | 62% / 84% | 29% | 45% | 48% |
| B | all 1,589 (leaky for VAL) | same | 47% / 70% | 60% / 86% | 69% (leak) | 55% | 48% |
| C | all 1,589, real clips 60% of the batch | .60/.15/.08/.17 | 49% / 69% | 64% / 86% | 69% (leak) | 64% | 45% |
| D | 841 clean extras | .45/.15/.10/.30 | 46% / 70% | 58% / 86% | 32% | 64% | 48% |
**Finding: no measurable effect.** T1, T1 without SoundScript, child phones and clean VAL (29 vs 32%) are the same inside the noise (+-10 points); the 40-point jump on VAL in arms B and C is the leak. Real-heavy batches (C) did not beat equal batches. Converted voices still do not add real variation; the gain from v3 to v4 came from the 5,208 real speakers in stage 1.

## v5.2 Verifier trained directly (arm D teacher, 3 seeds)

Model: pooled 2048-d embedding + 48 logits + intended sound id -> p(correct). Hard negatives: near-miss partner (50%), classifier's top wrong sound (20%), random (30%), letter-name and added-vowel clips, silence/noise/babble, clips of other sounds. Thresholds come only from the validation pool (honest). Nobody has listened to anything; all numbers are on machine-made or website test sets.

Accept-correct (AC) at a fixed accept-wrong (AW), thresholds set on validation only (honest):

| | AC T1 @10% | AC T1 @5% | T1 no SoundScript @5% | T3 real AW @5% | child iso AC @5% | child near AW @5% |
|---|---|---|---|---|---|---|
| v3 (earlier report) | 61% (AW 13%) | 53% (8%) | n/a | | | |
| v4 classifier p(intended) | 58% (AW 20%) | 45% (11%) | 58% | 11% | 41% | 3.4% |
| v5 verifier | 57% (AW 19%) | 51% (14%) | 66% | 14% | 39% | 4.2% |

Tuned on T1+T3 (optimistic): @10 v4 42% vs v5 47%; @5 v4 29% vs v5 40%.

Finding: the trained verifier is clearly better only when thresholds are tuned on the test data; on honest thresholds it is about the same as the classifier (AUC T1 vs T3 0.74 vs 0.76). The measured accept-wrong on T3 stays 14-20% when the target was 5-10%: calibration does not transfer from validation to T3. Letter names and Jugnu-like known-wrong clips still pass (Jugnu 33-42%). The v4 numbers above use the same machinery on the arm D embeddings, so they are not the v4 numbers in v4 sections (those had a VAL leak, see v5.3).
Caveat: honest AW on T3 above target means a "wrong" verdict is not safe to show a child.

## v5.4 Tiny students with both heads (classifier + verifier), all data, teacher soft outputs

Log-mel CNN (depthwise separable, ops: Conv, Gemm, Relu, ReduceMean/Max, Gather, LogSoftmax, Sigmoid: web-safe), 8,000 steps, KD from the arm D big model plus the big verifier. ONNX size, parity with torch 1e-6, one CPU thread, model only (numpy features add a few ms).

| size | params | ONNX | ms / clip | T1 top1 / top3 | T1 AC@10 honest (no SoundScript) | T1 AC@5 honest | T3 AW @10 | child iso AC @5 (near AW) |
|---|---|---|---|---|---|---|---|---|
| 1 MB | 343k | 1.38 MB | 0.7 | 32% / 62% | 57% (71%) | 49% | 15% | 48% (9%) |
| 3 MB | 752k | 3.01 MB | 1.6 | 40% / 65% | 60% (77%) | 47% | 14% | 49% (8%) |
| 5 MB | 1.2M | 4.80 MB | 2.3 | 31% / 61% | 54% (68%) | 50% | 12% | 50% (10%) |
| big (arm D) | about 300M | 633 MB fp16 | | 46% / 71% | 57% (74%) | 51% | 19% | 39% (4%) |

Finding: size from 1 to 5 MB does not buy accuracy; differences are inside the noise (T1 has 102 clips, about +-10 points). All three students match the big model on accept-correct at the measured thresholds because the verifier head is weak everywhere; they are worse on plain top-1 (32-40% vs 46%). Near-sound accept-wrong at 5% is 8-10% for tiny vs 4% for big. Pick the 3 MB one if a size is needed; 1 MB is fine for a first test.

## v5.5 Export
`export/v5/`: listener_v5_tiny_{1,3,5}mb.onnx (inputs `logmel` [1,1,64,T], `sid` int64; outputs `logprobs` [1,48], `pcorrect`), listener_v4_features.py (numpy), example.py, sids.json, thresholds.json, tiny_info.json. Big-model weights stay on spark (v5/runs/armD_voices_clean/final.pt); `scorer.py` interface unchanged.

## v5 Conclusion
- Error analysis: 25 of 51 T1 misses come from one source (SoundScript, 3/25 right; letter-name-like clips); UK vowel labels explain jbdowse. T1 without SoundScript: top-1 64%, top-3 90%.
- Trained verifier is no better than classifier on honest thresholds, better only when tuned on test data. Calibration does not transfer (T3 accept-wrong 14-19% vs target 5-10%).
- 15-voice data: no measurable effect after the VAL leak fix. The earlier v4 VALreal numbers and thresholds were inflated by that leak.
- What blocks telling a child "wrong": letter names and Jugnu-like clips still pass 30-40%; no test on real young children through the app mic; SoundScript and UK label mismatches; near-pair separation weak; thresholds not calibrated across sources. Nobody has listened to anything.

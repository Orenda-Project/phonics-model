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

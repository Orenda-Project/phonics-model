# Voice conversion review (VC): do the converted takes match their sources, and can this multiply the dataset?

Written 2026-12-11. Reviewer: independent (measure, do not praise). Everything below is a **measurement, not a verdict**. So far only the owner has listened to the converted takes. Nobody else has, and I did not listen either.
All audio stays on spark (`~/kamal/phonics-model/vcreview/`) and in the gitignored `vcreview/sample/`. Nothing here is committed. Anything derived from the reference course (ReadingCraft) is internal research only.

## Short answer

1. **The owner's ear is partly right.** By content measures the converted takes are about as close to their own source as two real takes of the same sound by the same speaker are to each other (phoneme-posterior distance, own vs other sounds: 0.41 to 0.48 for conversions, 0.54 for two real takes). Duration of the loud part is kept (median change 4 to 5 percent; natural take-to-take change is 11 percent). This content measure is loose, though: it does not see the s and v problems below.
2. **But five things are wrong or risky that a quick listen can miss:**
   - **Every Seed-VC take starts with a short click** (in the first 100 ms: plain Seed-VC 70 of 70 takes louder than -40 dB re the peak and 60 of 70 louder than -25 dB; Seed-VC f0 67 and 12 of 70; Chatterbox 6 and 0), then about 0.15 s of near silence, then the sound. The studio takes carry it (I checked the mp3 files). Cut the first 0.13 s before using any Seed-VC output.
   - **Chatterbox VC destroys the sound s**: the teacher's "s" goes from centre of gravity 8377 Hz to 610 Hz and becomes voiced (72 percent voiced frames). Take 353/363 for s are not an s.
   - **Seed-VC (22 kHz, takes 351/361) can turn the teacher's v into an f**: voiced share 0.95 to 0.26, high-band share 0.01 to 0.71 ("v gained hiss": yes, for that one take; mild for the course v). Seed-VC f0 keeps the buzz with some hiss added (HF 0.25); Chatterbox keeps the buzz.
   - **Seed-VC f0 (takes 352/362) partly voices the unvoiced fricatives** in the teacher's f (voiced 0.33 to 0.63) and s (0 to 0.25), and with the open-corpus voices it flattens s (centre of gravity 7745 to 2222 Hz).
   - Stops get longer (t: 0.14 s to 0.26 or 0.32 s with the open voices). Vowel F2 is 14 to 19 percent lower after conversion and F1 1 to 3 percent higher (noisy measure, low confidence, see section 1.6).
3. **It does not yet multiply the dataset.** Retraining the critic with real clips plus clips converted into 5 other voices, tested on a REAL held-out speaker (64 test clips, 2 folds), top-1 with the MLP: real only 0.250, real + Seed-VC 22 kHz 0.319 (+0.069, 95% interval 0.000 to +0.141), real + Seed-VC f0 0.253 (+0.003). With logistic regression: real only 0.328, with converted 0.297 and 0.312 (-0.031 and -0.016). Top-3 and the probability of the right sound go up a little in all 8 real + converted settings; top-1 does not clearly. Only two real speakers and test sets of 41 and 23 clips, so it is a hint, not a result.
4. **Recommendation:** keep VC as an optional, tier=research voice augmentation for the critic; do not count converted clips as new data, do not ship them, and do not use them to train anything that must learn pronunciation. The bottleneck is pronunciation variety (2 real speakers, 23 of 47 sounds with a teacher clip), and conversion keeps the source's exact timing and articulation. Details and a conditions list are in section 3.

## 0. What I measured, and how

Scripts are in `vcreview/scripts/` (run on spark in `.venv-a`). Same measure function for the source and the converted clip.

- Loud part = frames within 20 dB of the peak. (The 35 dB rule of `eval/gates.py` also counts the quiet noise the converters add, about -70 dB, so I report both.)
- Fricatives and h: spectral centre of gravity (COG), share of power above 3 kHz (HF), voiced frame fraction (Praat pitch 75 to 500 Hz).
- Stops: burst rise (biggest 20 ms jump of the 5 ms energy), release length, voiced share of the last 30 percent (vowel tail).
- Vowels: F1 and F2 at the midpoint (Praat Burg, max 5500 Hz), after removing each model's own median shift (that is what a voice change explains).
- Content independent of voice: `facebook/wav2vec2-lv-60-espeak-cv-ft` phoneme posteriors, DTW distance source vs converted (cosine of square-rooted posteriors), compared with the distance from the converted clip to the sources of all OTHER sounds (yardstick: ratio 0 = same, 1 = as far as another sound). Also: is the own source the closest of all sources.
- Critic (`critic/`, weak: 23 to 41 percent top-1 on real clips): p(intended sound) and top-1, source vs converted. To keep the source speaker out of the critic, teacher sources use `model_rc` and course sources use `model_human` (only 23 sounds).
- Yardstick for natural variation: the same measures between two real takes of the same sound by the teacher (19 pairs, 17 sounds): `results/natural_variation.json`. Median differences: loud-part length 11 percent (|log2| 0.15), COG 23 percent, voiced share 0.03, burst rise 4.6 dB, F1 and F2 7 and 8 percent (3 pairs only), content ratio 0.54.

Limits that apply to everything: 70 source clips (23 teacher sounds, 47 course clips), 2 real speakers, one target voice in Part 1, short clips of 0.2 to 1 s where all of these estimators are noisy, nobody checked by ear.

## 1. Part 1: each converted take against its own source

### 1.1 Which file is which

| take id | source | model | file on spark (`~/kamal/vc-phon/out/`) |
|---|---|---|---|
| 351 | teacher | Seed-VC (22 kHz) | `human-<sound>__seed.wav` |
| 352 | teacher | Seed-VC f0 44k | `human-<sound>__seedf0.wav` |
| 353 | teacher | Chatterbox VC | `human-<sound>__cbvc.wav` |
| 361 / 362 / 363 | course | same three | `rc-<name>__seed.wav`, `__seedf0.wav`, `__cbvc.wav` |

Rule found in `~/kamal/vc-phon/run_vc.py`: `src/<clip>.mp3` plus a 0.15 s digital-silence pad on both sides goes to the model with `alice_ref.wav` as the voice (30 diffusion steps, auto F0 adjust, seed 1). The studio folder `phonics-studio-local/voices/<accent>/<sound>/<take>.mp3` holds the same takes trimmed ("trim only"). I checked the mapping by sound and take id and by length (207 of 210 files matched on id; the studio omits the two sources `rc-u-long` and `rc-ure`, so it lists 204 takes and spark holds 210; I measured all 210). The source clips are the owner's own cuts (`vc-phon/srcwav`), which differ a little from the `refdata` cuts. 23 teacher sounds have exactly one source here, not the 41 takes.

### 1.2 The start click (needs the owner's attention first)

Seed-VC output begins with a short burst at t = 0 (a blip of about 25 to 50 ms, at about -6 to -30 dB below the sound), then 0.1 to 0.15 s of very quiet signal, then the sound. The input pad is digital silence, so this is made by the model, not copied. The studio mp3s start the same way (take 351 short-a: -26 dB in the first 25 ms, -60 dB until 0.2 s, then the sound). `trim only` keeps it, because the click is above the trim threshold. Chatterbox output starts clean. Cause not investigated (likely the streaming crossfade of the Seed-VC wrapper).
Why it matters: the gates (lead silence under 0.08 s), the critic's silence trimming and any length measure see 0.2 s of extra lead.

For all numbers below I zeroed the first 0.13 s of each converted clip first (the real sound can not start before 0.15 s). The click level itself is in the first table.

### 1.3 Per-model table (70 clips per model)

| measure | Seed-VC | Seed-VC f0 44k | Chatterbox VC |
|---|---|---|---|
| clips | 70 | 70 | 70 |
| loud part (within 20 dB of the peak), converted / source, median | 1.03 | 1.01 | 0.97 |
| loud part ratio, 10th to 90th percentile | 0.96 to 1.17 | 0.95 to 1.13 | 0.89 to 1.51 |
| clips whose loud part is longer by more than 25 percent | 4 | 4 | 9 |
| clips whose loud part is shorter by more than 25 percent | 1 | 2 | 0 |
| with the gates' 35 dB rule (adds quiet pre/post noise), converted / source | 1.01 | 1.01 | 0.97 |
| quiet floor, dB below peak (10th percentile of frames): source | -166 | -166 | -166 |
| quiet floor, dB below peak: converted | -168 | -168 | -165 |
| start artifact: loudest level in the first 100 ms, dB re peak, source | -166 | -166 | -166 |
| start artifact: converted (median) | -22 | -30 | -62 |
| converted clips whose first 100 ms is louder than -40 dB re peak | 70 of 70 | 67 of 70 | 6 of 70 |
| converted clips whose first 100 ms is louder than -25 dB re peak | 60 of 70 | 12 of 70 | 0 of 70 |
| source lead silence s (35 dB rule; input had a 0.15 s pad) | 0.175 | 0.175 | 0.175 |
| converted lead silence s (35 dB rule) | 0.180 | 0.185 | 0.175 |
| source trail silence s | 0.188 | 0.188 | 0.188 |
| converted trail silence s | 0.177 | 0.168 | 0.211 |
| DTW distance own source (phoneme posteriors) | 0.0185 | 0.0162 | 0.0221 |
| DTW distance to sources of other sounds (median) | 0.0454 | 0.0438 | 0.0453 |
| ratio own / other (0 = same, 1 = as far as another sound) | 0.42 | 0.41 | 0.48 |
| own source is the closest of all sources (rank 1) | 22 of 70 | 30 of 70 | 28 of 70 |
| own source in the closest 5 | 45 of 70 | 46 of 70 | 46 of 70 |
| Jensen-Shannon, phones heard: own source | 0.159 | 0.130 | 0.149 |
| Jensen-Shannon, phones heard: other sounds | 0.421 | 0.396 | 0.426 |
| mean drift score (higher = more drift; see formula) | 0.72 | 0.64 | 0.65 |
| critic p(intended), source | 0.285 | 0.285 | 0.285 |
| critic p(intended), converted | 0.268 | 0.275 | 0.208 |
| critic top-1 correct, source | 33% | 33% | 33% |
| critic top-1 correct, converted | 26% | 28% | 24% |
| critic: clips scored (sound known to the critic) | 46 | 46 | 46 |

How to read: "ratio own / other" 0.41 to 0.48 is at the level of two real takes (0.54). Duration is kept. The critic keeps about the same probability for Seed-VC (0.285 to 0.268 and 0.275) and loses more for Chatterbox (0.208); the critic is weak, so this is a hint only. Mean drift score (formula in `scripts/analyze_pairs.py`, a ranking aid): Seed-VC 0.72, Seed-VC f0 0.64, Chatterbox 0.65.

### 1.4 Fricatives, h and the question "did v gain hiss?"

| model | n | COG Hz src | COG Hz conv | HF>3k share src | conv | voiced frac src | conv | voiced sounds (v z zh th-v) conv voiced < 0.5 | voiced sounds: HF>3k share up by > 0.15 (more hiss) | unvoiced sounds (s f sh th h): conv voiced > 0.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| Seed-VC | 13 | 2584 | 4501 | 0.38 | 0.71 | 0.00 | 0.00 | 1 of 5 (src: 0) | 3 of 5 | 0 of 8 (src: 0) |
| Seed-VC f0 44k | 13 | 2584 | 2293 | 0.38 | 0.25 | 0.00 | 0.25 | 0 of 5 (src: 0) | 1 of 5 | 1 of 8 (src: 0) |
| Chatterbox VC | 13 | 2584 | 1130 | 0.38 | 0.13 | 0.00 | 0.39 | 0 of 5 (src: 0) | 0 of 5 | 1 of 8 (src: 0) |

Per sound and source (COG Hz / HF share / voiced fraction):

| sound | origin | source | Seed-VC | Seed-VC f0 44k | Chatterbox VC |
|---|---|---|---|---|---|
| cons-s | human | 8377 / 0.99 / 0.00 | 8716 / 0.98 / 0.00 | 3826 / 0.52 / 0.25 | 610 / 0.02 / 0.72 |
| cons-s | rc | 7745 / 0.97 / 0.00 | 8401 / 0.99 / 0.00 | 5548 / 0.95 / 0.00 | 1130 / 0.13 / 0.39 |
| digraph-sh | rc | 3764 / 0.45 / 0.00 | 4501 / 0.91 / 0.00 | 3894 / 0.70 / 0.00 | 2747 / 0.25 / 0.20 |
| cons-f | human | 4089 / 0.51 / 0.33 | 6276 / 0.78 / 0.30 | 1586 / 0.18 / 0.63 | 2571 / 0.37 / 0.39 |
| cons-f | rc | 5982 / 0.74 / 0.00 | 6625 / 0.81 / 0.00 | 3756 / 0.56 / 0.00 | 4246 / 0.65 / 0.00 |
| digraph-th-quiet | rc | 6415 / 0.80 / 0.00 | 8234 / 0.94 / 0.00 | 6364 / 0.94 / 0.00 | 4412 / 0.62 / 0.00 |
| cons-h | human | 1976 / 0.23 / 0.00 | 2591 / 0.28 / 0.00 | 2611 / 0.31 / 0.00 | 1266 / 0.11 / 0.19 |
| cons-h | rc | 2584 / 0.38 / 0.00 | 2416 / 0.27 / 0.00 | 2279 / 0.24 / 0.00 | 2229 / 0.27 / 0.00 |
| cons-v | human | 287 / 0.01 / 0.95 | 6369 / 0.71 / 0.26 | 2293 / 0.25 / 0.95 | 281 / 0.00 / 0.86 |
| cons-v | rc | 280 / 0.01 / 1.00 | 695 / 0.05 / 0.88 | 300 / 0.00 / 0.98 | 333 / 0.00 / 0.98 |
| cons-z | rc | 597 / 0.06 / 0.92 | 1071 / 0.11 / 0.87 | 437 / 0.01 / 0.98 | 303 / 0.00 / 0.96 |
| digraph-th-voiced | rc | 244 / 0.00 / 0.88 | 1740 / 0.18 / 0.87 | 384 / 0.00 / 0.98 | 292 / 0.00 / 0.88 |
| digraph-zh | rc | 1169 / 0.09 / 0.68 | 3175 / 0.51 / 0.64 | 1007 / 0.16 / 0.71 | 955 / 0.14 / 0.67 |

v and z, every take:

| clip | model | voiced frac | HF>3k share | COG Hz | tail HF>3k | loud part s |
|---|---|---|---|---|---|---|
| human-cons-v__cbvc | Chatterbox VC | 0.95 -> 0.86 | 0.01 -> 0.00 | 287 -> 281 | 0.00 -> 0.01 | 0.40 -> 0.35 |
| human-cons-v__seed | Seed-VC | 0.95 -> 0.26 | 0.01 -> 0.71 | 287 -> 6369 | 0.00 -> 0.62 | 0.40 -> 0.37 |
| human-cons-v__seedf0 | Seed-VC f0 44k | 0.95 -> 0.95 | 0.01 -> 0.25 | 287 -> 2293 | 0.00 -> 0.07 | 0.40 -> 0.38 |
| rc-v__cbvc | Chatterbox VC | 1.00 -> 0.98 | 0.01 -> 0.00 | 280 -> 333 | 0.02 -> 0.00 | 0.59 -> 0.57 |
| rc-v__seed | Seed-VC | 1.00 -> 0.88 | 0.01 -> 0.05 | 280 -> 695 | 0.02 -> 0.14 | 0.59 -> 0.60 |
| rc-v__seedf0 | Seed-VC f0 44k | 1.00 -> 0.98 | 0.01 -> 0.00 | 280 -> 300 | 0.02 -> 0.01 | 0.59 -> 0.62 |
| rc-z__cbvc | Chatterbox VC | 0.92 -> 0.96 | 0.06 -> 0.00 | 597 -> 303 | 0.10 -> 0.00 | 0.51 -> 0.49 |
| rc-z__seed | Seed-VC | 0.92 -> 0.87 | 0.06 -> 0.11 | 597 -> 1071 | 0.10 -> 0.30 | 0.51 -> 0.52 |
| rc-z__seedf0 | Seed-VC f0 44k | 0.92 -> 0.98 | 0.06 -> 0.01 | 597 -> 437 | 0.10 -> 0.02 | 0.51 -> 0.49 |

Reading, per model:
- **Seed-VC 22 kHz** keeps s, sh, f and th as hiss (COG and HF stay high or go up). But on the teacher's v the buzz is mostly gone and the hiss is big (voiced 0.95 to 0.26, HF 0.01 to 0.71, COG 287 to 6369 Hz): it is an f now. The voiced th (244 to 1740 Hz COG) and zh (HF 0.09 to 0.51) also gain hiss. The course v and z stay voiced with a little more hiss.
- **Seed-VC f0** keeps v, z, th-voiced and zh voiced (the teacher's v gains some hiss: HF 0.01 to 0.25, COG 287 to 2293 Hz, still 95 percent voiced), but the teacher's f becomes partly voiced (0.33 to 0.63, COG 4089 to 1586) and the teacher's s loses most of its HF (0.99 to 0.52, 25 percent voiced).
- **Chatterbox VC** keeps v, z buzz but thins every unvoiced fricative: s COG 8377 and 7745 to 610 and 1130 Hz with 72 and 39 percent voiced frames; h, f, th lose HF too. Judged by these numbers the converted s is not an s.

### 1.5 Stops and stop-like sounds

| model | n | burst rise dB src | conv | bursts present (>= 15 dB) src | conv | release s src | conv | vowel tail (voiced share of last 30%) src | conv | loud part s src | conv |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Seed-VC | 18 | 35 | 38 | 18 | 18 | 0.18 | 0.20 | 0.96 | 0.92 | 0.21 | 0.26 |
| Seed-VC f0 44k | 18 | 35 | 38 | 18 | 18 | 0.18 | 0.20 | 0.96 | 1.00 | 0.21 | 0.23 |
| Chatterbox VC | 18 | 35 | 35 | 18 | 18 | 0.18 | 0.21 | 0.96 | 0.85 | 0.21 | 0.28 |

(burst rise is the biggest 20 ms jump of the 5 ms energy curve; a continuous sound such as w or y can read high because of the lead-in from silence, so compare src with conv, not with the 15 dB rule.)

All bursts survive, release length and vowel tail stay close, but the loud part of a stop grows (Seed-VC 0.21 to 0.26 s, Chatterbox 0.21 to 0.28 s; f0 is the tightest). The worst single case is take 363 (Chatterbox, course t): 3.8 times longer.

### 1.6 Vowels (low confidence)

| model | n | F1 src | F1 conv | F2 src | F2 conv | median shift F1 (ratio) | median shift F2 | vowel clips with a residual above 15 percent in F1 or F2 |
|---|---|---|---|---|---|---|---|---|
| Seed-VC | 26 | 606 | 626 | 1587 | 1303 | 1.12 | 0.91 | 19 of 26 |
| Seed-VC f0 44k | 26 | 606 | 627 | 1587 | 1281 | 1.10 | 0.85 | 21 of 26 |
| Chatterbox VC | 26 | 606 | 615 | 1587 | 1366 | 1.08 | 1.02 | 16 of 26 |

| model | vowel clips | nearest source vowel is own sound | mean log distance to own source | mean log distance to nearest other-sound source |
|---|---|---|---|---|
| Seed-VC | 26 | 3 of 26 | 0.35 | 0.12 |
| Seed-VC f0 44k | 26 | 5 of 26 | 0.33 | 0.12 |
| Chatterbox VC | 26 | 6 of 26 | 0.24 | 0.10 |

The formant estimate on 0.2 to 0.5 s clips with different speakers is noisy: two real takes differ by 7 to 8 percent (3 pairs), while the table shows a 10 to 15 percent residual in F2 for most vowels. F1 barely moves; F2 falls in every model (Seed-VC f0 most). The "nearest source vowel is the own sound" test fails for most clips in all three models (3 to 6 of 26), but I cannot tell how much of that is the converter and how much the measure, because vowels sit close together after pooling two speakers. Do not use the formant numbers alone; use them to pick clips to listen to (the vowels short-e, short-i, short-a and r-air).

### 1.7 Where the worst cases are

Per sound, mean drift over its takes (worst 15, best 5):

| sound | mean drift | takes | loud-part dur ratio median | content ratio median | worst take |
|---|---|---|---|---|---|
| long-a | 1.36 | 3 | 0.96 | 0.17 | rc-a-long__cbvc |
| short-e | 1.34 | 6 | 0.96 | 0.72 | rc-e-short__seedf0 |
| short-i | 1.29 | 6 | 1.05 | 0.94 | human-short-i__seed |
| cons-s | 1.25 | 6 | 0.97 | 0.44 | human-cons-s__cbvc |
| cons-v | 1.21 | 6 | 0.96 | 0.69 | human-cons-v__seed |
| r-air | 1.16 | 3 | 0.99 | 0.80 | rc-air__seed |
| r-ure | 1.10 | 3 | 0.98 | 0.21 | rc-ure__seed |
| short-a | 1.01 | 6 | 1.00 | 0.38 | human-short-a__cbvc |
| digraph-th-voiced | 0.94 | 3 | 0.99 | 0.87 | rc-th_v__seed |
| long-i | 0.91 | 3 | 0.98 | 0.12 | rc-i-long__seedf0 |
| extra-qu | 0.87 | 6 | 1.34 | 0.48 | rc-qu__seed |
| schwa | 0.84 | 3 | 1.09 | 0.68 | rc-schwa__seedf0 |
| short-o | 0.83 | 6 | 1.04 | 0.31 | rc-o-short__seedf0 |
| long-o | 0.79 | 3 | 0.97 | 0.22 | rc-o-long__seedf0 |
| r-or | 0.78 | 3 | 0.95 | 0.36 | rc-or__cbvc |
| ... | | | | | |
| cons-w | 0.29 | 6 | 1.05 | 0.54 | rc-w__cbvc |
| stop-g | 0.24 | 6 | 1.13 | 0.17 | rc-g__seedf0 |
| cons-l | 0.23 | 6 | 0.99 | 0.21 | rc-l__seedf0 |
| cons-y | 0.18 | 6 | 1.00 | 0.40 | human-cons-y__seed |
| stop-j | 0.18 | 3 | 0.97 | 0.20 | rc-j__seedf0 |

**Listen to these first** (largest measured drift, all models; take id = studio take number; file = `<source>__<model>`):

| rank | take id (studio) | file | sound | drift | loud-part duration x | content ratio | biggest part | critic p(src) -> p(conv) |
|---|---|---|---|---|---|---|---|---|
| 1 | 351 | human-cons-v__seed | cons-v | 3.31 | 0.94 | 0.92 | cog 10.3 | 0.07 -> 0.03 |
| 2 | 353 | human-cons-s__cbvc | cons-s | 3.11 | 0.93 | 0.57 | cog 8.7 | 0.08 -> 0.01 |
| 3 | 363 | rc-a-long__cbvc | long-a | 2.32 | 0.90 | 0.80 | F2 7.0 | n/a |
| 4 | 363 | rc-s__cbvc | cons-s | 2.25 | 0.98 | 0.25 | cog 6.4 | 0.42 -> 0.04 |
| 5 | 351 | human-short-i__seed | short-i | 2.08 | 1.08 | 1.17 | F2 4.5 | 0.44 -> 0.00 |
| 6 | 352 | human-cons-v__seedf0 | cons-v | 1.85 | 0.95 | 0.74 | cog 6.9 | 0.07 -> 0.01 |
| 7 | 352 | human-short-i__seedf0 | short-i | 1.79 | 1.11 | 0.97 | F2 3.7 | 0.44 -> 0.02 |
| 8 | 361 | rc-th_v__seed | digraph-th-voiced | 1.75 | 1.03 | 0.84 | cog 6.5 | n/a |
| 9 | 361 | rc-air__seed | r-air | 1.72 | 0.99 | 0.80 | F2 3.8 | n/a |
| 10 | 352 | human-cons-f__seedf0 | cons-f | 1.60 | 0.72 | 1.19 | cog 3.2 | 0.00 -> 0.00 |
| 11 | 362 | rc-e-short__seedf0 | short-e | 1.53 | 0.95 | 0.88 | F2 2.9 | 0.00 -> 0.00 |
| 12 | 351 | human-short-u__seed | short-u | 1.49 | 1.02 | 0.13 | F1 2.9 | 0.01 -> 0.02 |
| 13 | 353 | human-short-a__cbvc | short-a | 1.47 | 0.94 | 0.54 | F2 3.4 | 0.93 -> 0.34 |
| 14 | 361 | rc-e-short__seed | short-e | 1.44 | 0.98 | 0.92 | F2 4.0 | 0.00 -> 0.00 |
| 15 | 362 | rc-o-short__seedf0 | short-o | 1.42 | 1.03 | 0.79 | F2 2.6 | 0.01 -> 0.95 |
| 16 | 352 | human-short-e__seedf0 | short-e | 1.42 | 0.96 | 0.34 | F2 3.0 | 0.22 -> 0.01 |
| 17 | 352 | human-short-a__seedf0 | short-a | 1.41 | 1.17 | 0.60 | F2 2.8 | 0.93 -> 0.52 |
| 18 | 353 | human-short-e__cbvc | short-e | 1.41 | 1.02 | 0.56 | F2 3.5 | 0.22 -> 0.16 |
| 19 | 351 | human-short-e__seed | short-e | 1.39 | 0.94 | 0.23 | F2 3.9 | 0.22 -> 0.01 |
| 20 | 362 | rc-i-long__seedf0 | long-i | 1.34 | 1.05 | 0.12 | F2 3.2 | n/a |
| 21 | 352 | human-cons-s__seedf0 | cons-s | 1.33 | 0.94 | 0.85 | cog 2.6 | 0.08 -> 0.00 |
| 22 | 363 | rc-a-short__cbvc | short-a | 1.33 | 1.01 | 0.34 | F1 3.2 | 0.02 -> 0.58 |
| 23 | 361 | rc-ure__seed | r-ure | 1.29 | 0.98 | 0.21 | F2 3.7 | n/a |
| 24 | 361 | rc-zh__seed | digraph-zh | 1.27 | 1.04 | 0.70 | cog 3.3 | n/a |
| 25 | 361 | rc-p__seed | stop-p | 1.25 | 1.12 | 1.06 | tail_voiced 2.5 | 0.00 -> 0.00 |
| 26 | 361 | rc-qu__seed | extra-qu | 1.24 | 1.17 | 1.26 | content 2.1 | 0.01 -> 0.00 |
| 27 | 362 | rc-ure__seedf0 | r-ure | 1.24 | 1.01 | 0.11 | F2 3.4 | n/a |
| 28 | 362 | rc-o-long__seedf0 | long-o | 1.21 | 0.98 | 0.66 | F2 2.4 | n/a |
| 29 | 363 | rc-t__cbvc | stop-t | 1.21 | 3.81 | 0.11 | duration 3.3 | 0.01 -> 0.00 |
| 30 | 361 | rc-e-long__seed | long-e | 1.18 | 0.99 | 0.44 | F2 3.2 | n/a |

Short version of that list: (1) the teacher v through 351 and 352, (2) the s through 353 and 363, (3) the teacher f through 352, (4) short-i, short-e, short-a through all models, (5) long-a through 363, (6) voiced th and zh through 361, (7) r-air, r-ure, short-u through 361/351. Rank 29 (363, course t) is an outlier on length only.
The critic columns show p(intended) falling to 0.00 to 0.03 for several vowels and the s in the converted version (the critic is weak, but it agrees with the direction for s, v, short-i and short-e).

## 2. Part 2: can this multiply the dataset? (trial with 6 new voices)

### 2.1 Setup

- **Sources:** all 88 real clips of `refdata/manifest.jsonl` (41 teacher takes, 47 course clips).
- **Targets:** 6 speakers of the open corpus **VCTK** (CSTR VCTK Corpus v0.92, University of Edinburgh, licence **CC BY 4.0**, attribution required if reused). I read only the files I needed from the zip mirror `arampacha/vctk_22kHz` on Hugging Face with HTTP range requests. 15 s of reference per voice (3 to 5 trimmed utterances joined with 0.15 s gaps), 8 further utterances per speaker kept as a real comparison. Gender was checked by F0 (all as expected); the accent labels are my recollection of the VCTK speaker table and are not verified.

| voice | median F0 of the target's own recording (Hz) | median F0 of our converted voiced sounds (Hz, Seed-VC f0) |
|---|---|---|
| p225 UK woman | 177 | 175 |
| p276 UK woman | 229 | 233 |
| p299 US woman | 171 | 175 |
| p232 UK man | 115 | 118 |
| p334 US man | 103 | 104 |
| p345 US man | 94 | 93 |

- **Models:** the owner's Seed-VC setup, read-only (code copied to `vcreview/seedvc/`, checkpoints symlinked, spark venv of `sound-garden-voice`), same settings as his run. **Both Seed-VC variants** were run on all 88 clips x 6 voices (1056 clips) because Part 1 gave no single winner: Seed-VC f0 44k is closest on content and critic score with Alice, plain Seed-VC keeps the unvoiced fricatives. I did not run Chatterbox (it destroys s).
- **Start click:** all 1056 trial clips had it (the first run kept it). I zeroed the first 0.13 s and re-trimmed (`scripts/retrim_trial.py`). A first critic run on the clips with the click was thrown away.
- Output: `~/kamal/phonics-model/vcreview/trial/{f0,plain}/<voice>/<clip>.wav` (22.05 kHz mono) and `trial/manifest_{f0,plain}.jsonl` (`tier=research`, `status=converted`, `src_clip`, `src_spk`, `spk=vc_<voice>`, `model`, `accent`, `note`). Copies of the two manifests are in `results/` (no audio). Course-derived rows say "internal only".

### 2.2 (a) Drift of the trial clips, all 528 per model

Summary over 528 clips each (full tables in `results/trial_*_pooled_tables.md` and per voice in `results/trial_*_byvoice_tables.md`):

| measure | Seed-VC f0 44k | Seed-VC 22k | Part 1 with Alice, same models (f0 / 22k) |
|---|---|---|---|
| loud part, converted / source, median | 1.09 | 1.06 | 1.01 / 1.03 |
| clips more than 25 percent longer | 190 of 528 | 129 of 528 | 4 / 4 of 70 |
| content ratio own / other (natural take-to-take 0.54) | 0.52 | 0.52 | 0.41 / 0.42 |
| own source is the closest of all | 212 of 528 | 205 of 528 | 30 / 22 of 70 |
| mean drift score | 0.74 | 0.66 | 0.64 / 0.72 |

The open voices drift more than Alice: more clips get longer (the man's voice p345 is worst: 1.39 and 1.26 times), and the content ratio is at the natural level (0.52). Unvoiced fricatives, per sound over 6 voices, source then converted (COG Hz / HF share / voiced fraction):

| sound | clips per mode | source | Seed-VC f0 44k | Seed-VC 22k |
|---|---|---|---|---|
| cons-s | 18 | 7745 / 0.97 / 0.00 | 2222 / 0.33 / 0.20 | 5043 / 0.92 / 0.06 |
| digraph-sh | 6 | 3764 / 0.45 / 0.00 | 2865 / 0.37 / 0.05 | 3461 / 0.54 / 0.00 |
| cons-f | 18 | 4493 / 0.56 / 0.05 | 1038 / 0.17 / 0.27 | 3899 / 0.57 / 0.16 |
| digraph-th-quiet | 6 | 6415 / 0.80 / 0.00 | 4101 / 0.66 / 0.07 | 6191 / 0.94 / 0.05 |
| cons-h | 18 | 2482 / 0.26 / 0.00 | 1044 / 0.07 / 0.14 | 1794 / 0.17 / 0.12 |
| cons-v | 18 | 287 / 0.01 / 1.00 | 268 / 0.00 / 0.85 | 413 / 0.02 / 0.85 |
| cons-z | 6 | 595 / 0.06 / 0.92 | 338 / 0.00 / 0.96 | 415 / 0.01 / 0.90 |
| digraph-th-voiced | 6 | 244 / 0.00 / 0.88 | 229 / 0.00 / 0.92 | 518 / 0.04 / 0.90 |
| digraph-zh | 6 | 1170 / 0.09 / 0.68 | 928 / 0.17 / 0.70 | 1228 / 0.22 / 0.68 |

- **f0 mode damages s, f, h and th** with these voices (s: COG 7745 to 2222 Hz, HF 0.97 to 0.33; f: HF 0.56 to 0.17). Plain Seed-VC mostly keeps them.
- **v gained hiss: plain Seed-VC 6 of 18 v clips** (HF up by more than 0.15) and 5 of 18 v clips lost the buzz (voiced share under 0.5); **f0: 0 of 18**.
- Stops get longer: median loud part of t 0.14 s to 0.32 s (f0) and 0.26 s (plain); the stop group 1.39 times (f0) and 1.13 times (plain).

### 2.3 (b) Did the 6 voices become different voices?

Measured on the converted clips with `microsoft/wavlm-base-plus-sv` x-vectors (centroids of 88 clips per voice; cosine distance; Seed-VC f0 shown, plain is the same within 0.02). x-vectors of 0.3 to 1 s isolated sounds are weak, so use the numbers only to compare voices with each other.

Distance between voice centroids (0 = same voice):

| | p225 UK woman | p232 UK man | p276 UK woman | p299 US woman | p334 US man | p345 US man | Alice |
|---|---|---|---|---|---|---|---|
| p225 UK woman | 0.00 | 0.08 | 0.30 | 0.22 | 0.15 | 0.19 | 0.28 |
| p232 UK man | 0.08 | 0.00 | 0.34 | 0.26 | 0.05 | 0.14 | 0.27 |
| p276 UK woman | 0.30 | 0.34 | 0.00 | 0.06 | 0.39 | 0.48 | 0.09 |
| p299 US woman | 0.22 | 0.26 | 0.06 | -0.00 | 0.33 | 0.45 | 0.13 |
| p334 US man | 0.15 | 0.05 | 0.39 | 0.33 | 0.00 | 0.15 | 0.33 |
| p345 US man | 0.19 | 0.14 | 0.48 | 0.45 | 0.15 | 0.00 | 0.35 |
| Alice | 0.28 | 0.27 | 0.09 | 0.13 | 0.33 | 0.35 | 0.00 |

- Mean distance among the 6 output voices: **0.238 (f0), 0.235 (plain)**; among the 6 real VCTK speakers (full sentences) it is 0.353. Mean distance from the outputs to Alice: **0.241 (f0), 0.231 (plain)**.
- A single clip is given to the right one of the 6 voices by the other clips of that voice: 306 of 528 (f0) and 317 of 528 (plain); chance is 1 in 6 (88 of 528). A clip is nearest to its own target's real recording in 228 of 528 (f0).
- Pitch follows the target (table above), so the voices differ in pitch from 93 to 237 Hz.
- **No collapse, but the voices are not six independent voices.** By x-vector there are about three groups: {p276, p299, Alice} (distances 0.04 to 0.10: two of the six new voices add little beyond Alice), {p225, p232, p334} (0.05 to 0.13, a woman and two men in one group: the x-vector mostly sees what the converter keeps of the source), and the low man p345 on his own. The teacher's and the course voice themselves sit near p276/p299 and p225/p232 respectively.

### 2.4 (c) The key test: does the critic get better on a REAL held-out speaker?

Method (`scripts/critic_trial.py`, `scripts/summarize_critic.py`, `scripts/pooled_critic.py`): we have only two real speakers, so there are two folds. **A:** train on the course voice, test on the 41 real teacher takes. **B:** train on the teacher, test on the 23 real course clips of the sounds the teacher recorded. Converted clips in a fold come only from the training speaker's own clips, in 5 voices (p225, p276, p299, p232, p334; p345 held back), so nothing from the test speaker leaks. Training uses `critic/train_critic.py` (my copy, with a flag to skip its own validation loop; diff in `scripts/critic_patch/`) with the config fixed to the selected one (WavLM layer 10 + gate features + MLP) and a second one (WavLM layer 8 + gates + logistic regression). MLP runs have 5 seeds (the seed changes the start weights; the spread is big: sd 0.03 to 0.06 in top-1). Controls: real only; real only with 5 times more augmented copies (same number of training rows as real + converted); converted only.

Per fold, MLP config (mean over 5 seeds; "gained / lost" = real test clips that flipped, vs real only):

| fold | config | training data | train clips | top-1 mean (sd over seeds) | top-3 | mean p(intended) | clips gained / lost vs real only | top-1 difference vs real only, 95% interval |
|---|---|---|---|---|---|---|---|---|
| A (test n=41) | wavlm10_gates_mlp | real_only | 47 | 0.176 (0.039, 5 seeds) | 0.439 | 0.150 | - | - |
| A (test n=41) | wavlm10_gates_mlp | conv5_only_f0 | 235 | 0.132 (0.040, 5 seeds) | 0.400 | 0.129 | 1 / 1 | -0.044 [-0.127, +0.029] |
| A (test n=41) | wavlm10_gates_mlp | conv5_only_plain | 235 | 0.215 (0.052, 5 seeds) | 0.493 | 0.197 | 6 / 2 | +0.039 [-0.068, +0.146] |
| A (test n=41) | wavlm10_gates_mlp | real+conv1_f0 | 94 | 0.171 (0.046, 5 seeds) | 0.444 | 0.154 | 0 / 0 | -0.005 [-0.054, +0.044] |
| A (test n=41) | wavlm10_gates_mlp | real+conv1_plain | 94 | 0.254 (0.053, 5 seeds) | 0.527 | 0.224 | 3 / 1 | +0.078 [-0.000, +0.166] |
| A (test n=41) | wavlm10_gates_mlp | real+conv5_f0 | 282 | 0.161 (0.029, 5 seeds) | 0.483 | 0.153 | 1 / 0 | -0.015 [-0.073, +0.044] |
| A (test n=41) | wavlm10_gates_mlp | real+conv5_plain | 282 | 0.244 (0.034, 5 seeds) | 0.537 | 0.216 | 7 / 1 | +0.068 [-0.029, +0.176] |
| A (test n=41) | wavlm10_gates_mlp | real_only_aug30 | 47 | 0.200 (0.018, 5 seeds) | 0.366 | 0.171 | 2 / 0 | +0.024 [-0.049, +0.102] |
| B (test n=23) | wavlm10_gates_mlp | real_only | 41 | 0.383 (0.051, 5 seeds) | 0.617 | 0.352 | - | - |
| B (test n=23) | wavlm10_gates_mlp | conv5_only_f0 | 205 | 0.391 (0.055, 5 seeds) | 0.670 | 0.364 | 3 / 2 | +0.009 [-0.139, +0.165] |
| B (test n=23) | wavlm10_gates_mlp | conv5_only_plain | 205 | 0.357 (0.017, 5 seeds) | 0.626 | 0.330 | 0 / 3 | -0.026 [-0.165, +0.096] |
| B (test n=23) | wavlm10_gates_mlp | real+conv1_f0 | 82 | 0.391 (0.027, 5 seeds) | 0.652 | 0.386 | 0 / 1 | +0.009 [-0.070, +0.078] |
| B (test n=23) | wavlm10_gates_mlp | real+conv1_plain | 82 | 0.426 (0.043, 5 seeds) | 0.635 | 0.397 | 1 / 1 | +0.043 [-0.061, +0.139] |
| B (test n=23) | wavlm10_gates_mlp | real+conv5_f0 | 246 | 0.417 (0.065, 5 seeds) | 0.678 | 0.403 | 1 / 1 | +0.035 [-0.096, +0.139] |
| B (test n=23) | wavlm10_gates_mlp | real+conv5_plain | 246 | 0.452 (0.044, 5 seeds) | 0.661 | 0.420 | 0 / 0 | +0.070 [+0.000, +0.139] |
| B (test n=23) | wavlm10_gates_mlp | real_only_aug30 | 41 | 0.374 (0.059, 5 seeds) | 0.609 | 0.342 | 0 / 0 | -0.009 [-0.061, +0.035] |

Both folds pooled (64 real test clips; difference vs real only with a bootstrap over clips; both configs):

| config | training data | pooled top-1 (64 clips) | real only | difference [95% interval] | clips gained / lost | pooled top-3 diff | pooled p(intended) diff |
|---|---|---|---|---|---|---|---|
| wavlm10_gates_mlp | conv5_only_f0 | 0.225 | 0.250 | -0.025 [-0.100, +0.050] | 4 / 3 | -0.006 | -0.005 |
| wavlm10_gates_mlp | conv5_only_plain | 0.266 | 0.250 | +0.016 [-0.069, +0.097] | 6 / 5 | +0.037 | +0.012 |
| wavlm10_gates_mlp | real+conv1_f0 | 0.250 | 0.250 | -0.000 [-0.041, +0.041] | 0 / 1 | +0.016 | +0.019 |
| wavlm10_gates_mlp | real+conv1_plain | 0.316 | 0.250 | +0.066 [+0.003, +0.128] | 4 / 2 | +0.062 | +0.059 |
| wavlm10_gates_mlp | real+conv5_f0 | 0.253 | 0.250 | +0.003 [-0.053, +0.056] | 2 / 1 | +0.050 | +0.027 |
| wavlm10_gates_mlp | real+conv5_plain | 0.319 | 0.250 | +0.069 [+0.000, +0.141] | 7 / 1 | +0.078 | +0.067 |
| wavlm10_gates_mlp | real_only_aug30 | 0.262 | 0.250 | +0.013 [-0.038, +0.072] | 2 / 0 | -0.050 | +0.006 |
| wavlm8_gates_lr | conv5_only_f0 | 0.297 | 0.328 | -0.031 [-0.172, +0.109] | 9 / 11 | +0.094 | +0.062 |
| wavlm8_gates_lr | conv5_only_plain | 0.250 | 0.328 | -0.078 [-0.203, +0.047] | 6 / 11 | +0.188 | +0.038 |
| wavlm8_gates_lr | real+conv1_f0 | 0.359 | 0.328 | +0.031 [-0.047, +0.125] | 5 / 3 | +0.094 | +0.062 |
| wavlm8_gates_lr | real+conv1_plain | 0.312 | 0.328 | -0.016 [-0.125, +0.094] | 6 / 7 | +0.172 | +0.064 |
| wavlm8_gates_lr | real+conv5_f0 | 0.312 | 0.328 | -0.016 [-0.141, +0.109] | 8 / 9 | +0.172 | +0.079 |
| wavlm8_gates_lr | real+conv5_plain | 0.297 | 0.328 | -0.031 [-0.141, +0.078] | 6 / 8 | +0.141 | +0.089 |
| wavlm8_gates_lr | real_only_aug30 | 0.344 | 0.328 | +0.016 [-0.078, +0.109] | 5 / 4 | +0.031 | +0.046 |

What it says:
- **Real only: top-1 0.250 (MLP) and 0.328 (LR)** on the real held-out speakers. This matches `critic/REPORT.md` (0.24 for the teacher fold).
- **Real + converted in 5 voices (plain Seed-VC):** MLP 0.319 (+0.069, interval 0.000 to +0.141; folds A +0.068, B +0.070); LR 0.297 (-0.031). **With f0:** MLP 0.253 (+0.003); LR 0.312 (-0.016). One converted voice does as well as five (MLP plain +0.066), so more voices of the same clips add nothing.
- **Top-3 and p(intended)** go up in all 8 real + converted settings (top-3 +0.016 to +0.172, p(intended) +0.019 to +0.089), more than the augmentation control (top-3 -0.050 and +0.031, p +0.006 and +0.046). That is the only consistent sign of a gain.
- **Converted only (no real clips)** reaches 0.23 to 0.30 top-1 on the real speakers (MLP 0.225 and 0.266, LR 0.297 and 0.250), the same level as real only (0.250 and 0.328): the converted clips carry the sound identity of their source and nothing more.
- **Verdict by the rule you set:** held-out accuracy on real clips went up only for one of four model/config pairs and all intervals touch zero; the other three are flat or lower. So: **no clear gain; flat for f0, a weak hint for plain Seed-VC with the MLP.** Not enough to call this a way to multiply the dataset.

## 3. Recommendation and risks

**Recommendation.**
1. Do not count converted clips as new data. At most use them as a research-only voice augmentation for the critic and for robustness checks, flagged `tier=research`, `status=converted` with `src_clip` kept.
2. Do not train or ship anything that must pronounce a sound from converted clips. They carry the source's exact timing and articulation (the converters follow the source frames), so they add voice variety but zero pronunciation variety. Two real speakers is the real limit; more real teacher takes or harvested clips fix that, conversion does not.
3. If you still use them: plain Seed-VC for unvoiced fricatives (s, sh, f, th, h) and f0 for the rest; never Chatterbox for s and the other fricatives; cut the first 0.13 s of every Seed-VC clip; re-measure each converted clip against its source with `scripts/vc_measure.py` and drop clips with a COG change over 50 percent, a voiced-fraction change over 0.4 (v, z, f, s), a loud part more than 1.25 times the source, or a changed burst. Keep per-sound listening checks by a human.
4. Before spending more, repeat the critic test when the harvest has 4 or more real speakers (leave-one-speaker-out, many folds): if top-1 on real held-out speakers goes up by 0.05 or more in most folds, conversion is worth keeping; if not, drop it.
5. Listen first to the list in section 1.7 and to the page `vcreview/sample/index.html` (12 sounds, source, Alice, 3 trial voices).

**Risks.**
- Conversion can smooth away the features that make an isolated sound correct. Seen here: v to f, s to a buzz, voiced f, longer stops, drifting F2 in vowels. A critic trained on these may learn to accept them.
- Converted clips share the source's timing: no extra pronunciation, and a critic can be fooled into learning the converter's artifacts (the click, the quiet floor at -70 dB, the 44.1 kHz vocoder spectrum) as "the sound". I did not test that directly.
- Everything derived from the reference course stays research-only: the converted clips, the manifests and the page. The VCTK reference voices are CC BY 4.0, so any reuse needs attribution. The Seed-VC and Chatterbox model licences were not checked here.
- The critic, the formant estimate and the content distance are all weak on 0.2 to 1 s clips. Test sets are 41 and 23 clips from two real speakers. Treat the critic test as a hint.
- The studio takes still contain the Seed-VC click; if they are used elsewhere they need the cut.

## 4. Files

- `vcreview/REPORT.md` (this file), `vcreview/scripts/` (all code), `vcreview/results/` (tables, json, manifests without audio), `vcreview/sample/index.html` (gitignored, local listening page, contains course-derived audio).
- On spark: `~/kamal/phonics-model/vcreview/` with `trial/` (converted clips and manifests), `voices/` (VCTK references), `work/`, `critic/` (copy with `--no-loso` and `CRITIC_SEED`), `seedvc/` (code copy).
- Repro order: `build_pairs_alice.py` and `vc_measure.py`, `score_critic_pairs.py`, `analyze_pairs.py` (Part 1); `fetch_vctk.py`, `conv_trial.py`, `retrim_trial.py`, `build_pairs_trial.py`, `vc_measure.py`, `spk_diversity.py`, `natural_variation.py`, `critic_trial.py`, `summarize_critic.py`, `pooled_critic.py` (Part 2); `build_sample.py`, `make_report.py`.

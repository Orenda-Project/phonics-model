"""Assemble REPORT.md from the hand-written text below and the tables in results/. Run: python3 scripts/make_report.py"""
import os, re, json
V = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
R = lambda f: open(os.path.join(V, "results", f)).read().strip()
t1 = R("part1_tables.md")
def sect(txt, name):
    i = txt.index(name); j = txt.find("\n### ", i + 5)
    return txt[i:(j if j > 0 else len(txt))].strip().split("\n", 1)[1].strip()
def lines(txt, name, n):
    return "\n".join(sect(txt, name).split("\n")[:n])
tf = R("trial_f0_pooled_tables.md"); tp = R("trial_plain_pooled_tables.md")
sp = {m: json.load(open(os.path.join(V, "results", f"speaker_{m}.json"))) for m in ("f0", "plain")}
cd = sp["f0"]["output_centroid_cosdist"]
vn = ["out_vc_p225", "out_vc_p232", "out_vc_p276", "out_vc_p299", "out_vc_p334", "out_vc_p345", "out_alice"]
lab = {"out_vc_p225": "p225 UK woman", "out_vc_p232": "p232 UK man", "out_vc_p276": "p276 UK woman", "out_vc_p299": "p299 US woman", "out_vc_p334": "p334 US man", "out_vc_p345": "p345 US man", "out_alice": "Alice"}
dist = "| | " + " | ".join(lab[v] for v in vn) + " |\n|---|" + "---|" * len(vn) + "\n" + "\n".join(f"| {lab[a]} | " + " | ".join(f"{cd[a][b]:.2f}" for b in vn) + " |" for a in vn)
f0t = sp["f0"]["median_f0_Hz_outputs"]; f0r = sp["f0"]["median_f0_Hz_target_ref"]
f0tab = "| voice | median F0 of the target's own recording (Hz) | median F0 of our converted voiced sounds (Hz, Seed-VC f0) |\n|---|---|---|\n" + "\n".join(f"| {lab['out_vc_'+k]} | {f0r[k]:.0f} | {f0t['vc_'+k]} |" for k in f0r)
txt = f"""# Voice conversion review (VC): do the converted takes match their sources, and can this multiply the dataset?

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

{sect(t1, '### Per-model summary')}

How to read: "ratio own / other" 0.41 to 0.48 is at the level of two real takes (0.54). Duration is kept. The critic keeps about the same probability for Seed-VC (0.285 to 0.268 and 0.275) and loses more for Chatterbox (0.208); the critic is weak, so this is a hint only. Mean drift score (formula in `scripts/analyze_pairs.py`, a ranking aid): Seed-VC 0.72, Seed-VC f0 0.64, Chatterbox 0.65.

### 1.4 Fricatives, h and the question "did v gain hiss?"

{sect(t1, '### Fricatives (s,')}

Per sound and source (COG Hz / HF share / voiced fraction):

{sect(t1, '### Fricatives, one row')}

v and z, every take:

{sect(t1, '### Sound v and z')}

Reading, per model:
- **Seed-VC 22 kHz** keeps s, sh, f and th as hiss (COG and HF stay high or go up). But on the teacher's v the buzz is mostly gone and the hiss is big (voiced 0.95 to 0.26, HF 0.01 to 0.71, COG 287 to 6369 Hz): it is an f now. The voiced th (244 to 1740 Hz COG) and zh (HF 0.09 to 0.51) also gain hiss. The course v and z stay voiced with a little more hiss.
- **Seed-VC f0** keeps v, z, th-voiced and zh voiced (the teacher's v gains some hiss: HF 0.01 to 0.25, COG 287 to 2293 Hz, still 95 percent voiced), but the teacher's f becomes partly voiced (0.33 to 0.63, COG 4089 to 1586) and the teacher's s loses most of its HF (0.99 to 0.52, 25 percent voiced).
- **Chatterbox VC** keeps v, z buzz but thins every unvoiced fricative: s COG 8377 and 7745 to 610 and 1130 Hz with 72 and 39 percent voiced frames; h, f, th lose HF too. Judged by these numbers the converted s is not an s.

### 1.5 Stops and stop-like sounds

{sect(t1, '### Stops')}

All bursts survive, release length and vowel tail stay close, but the loud part of a stop grows (Seed-VC 0.21 to 0.26 s, Chatterbox 0.21 to 0.28 s; f0 is the tightest). The worst single case is take 363 (Chatterbox, course t): 3.8 times longer.

### 1.6 Vowels (low confidence)

{sect(t1, '### Vowels: F1')}

{sect(t1, '### Vowel identity')}

The formant estimate on 0.2 to 0.5 s clips with different speakers is noisy: two real takes differ by 7 to 8 percent (3 pairs), while the table shows a 10 to 15 percent residual in F2 for most vowels. F1 barely moves; F2 falls in every model (Seed-VC f0 most). The "nearest source vowel is the own sound" test fails for most clips in all three models (3 to 6 of 26), but I cannot tell how much of that is the converter and how much the measure, because vowels sit close together after pooling two speakers. Do not use the formant numbers alone; use them to pick clips to listen to (the vowels short-e, short-i, short-a and r-air).

### 1.7 Where the worst cases are

Per sound, mean drift over its takes (worst 15, best 5):

{sect(t1, '### Per sound')}

**Listen to these first** (largest measured drift, all models; take id = studio take number; file = `<source>__<model>`):

{sect(t1, '### Listen to these first')}

Short version of that list: (1) the teacher v through 351 and 352, (2) the s through 353 and 363, (3) the teacher f through 352, (4) short-i, short-e, short-a through all models, (5) long-a through 363, (6) voiced th and zh through 361, (7) r-air, r-ure, short-u through 361/351. Rank 29 (363, course t) is an outlier on length only.
The critic columns show p(intended) falling to 0.00 to 0.03 for several vowels and the s in the converted version (the critic is weak, but it agrees with the direction for s, v, short-i and short-e).

## 2. Part 2: can this multiply the dataset? (trial with 6 new voices)

### 2.1 Setup

- **Sources:** all 88 real clips of `refdata/manifest.jsonl` (41 teacher takes, 47 course clips).
- **Targets:** 6 speakers of the open corpus **VCTK** (CSTR VCTK Corpus v0.92, University of Edinburgh, licence **CC BY 4.0**, attribution required if reused). I read only the files I needed from the zip mirror `arampacha/vctk_22kHz` on Hugging Face with HTTP range requests. 15 s of reference per voice (3 to 5 trimmed utterances joined with 0.15 s gaps), 8 further utterances per speaker kept as a real comparison. Gender was checked by F0 (all as expected); the accent labels are my recollection of the VCTK speaker table and are not verified.

{f0tab}

- **Models:** the owner's Seed-VC setup, read-only (code copied to `vcreview/seedvc/`, checkpoints symlinked, spark venv of `sound-garden-voice`), same settings as his run. **Both Seed-VC variants** were run on all 88 clips x 6 voices (1056 clips) because Part 1 gave no single winner: Seed-VC f0 44k is closest on content and critic score with Alice, plain Seed-VC keeps the unvoiced fricatives. I did not run Chatterbox (it destroys s).
- **Start click:** all 1056 trial clips had it (the first run kept it). I zeroed the first 0.13 s and re-trimmed (`scripts/retrim_trial.py`). A first critic run on the clips with the click was thrown away.
- Output: `~/kamal/phonics-model/vcreview/trial/{{f0,plain}}/<voice>/<clip>.wav` (22.05 kHz mono) and `trial/manifest_{{f0,plain}}.jsonl` (`tier=research`, `status=converted`, `src_clip`, `src_spk`, `spk=vc_<voice>`, `model`, `accent`, `note`). Copies of the two manifests are in `results/` (no audio). Course-derived rows say "internal only".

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

{open(os.path.join(V, 'results', 'trial_extra_tables.md')).read().split('### Trial: per target voice')[0].split(chr(10), 2)[2].strip()}

- **f0 mode damages s, f, h and th** with these voices (s: COG 7745 to 2222 Hz, HF 0.97 to 0.33; f: HF 0.56 to 0.17). Plain Seed-VC mostly keeps them.
- **v gained hiss: plain Seed-VC 6 of 18 v clips** (HF up by more than 0.15) and 5 of 18 v clips lost the buzz (voiced share under 0.5); **f0: 0 of 18**.
- Stops get longer: median loud part of t 0.14 s to 0.32 s (f0) and 0.26 s (plain); the stop group 1.39 times (f0) and 1.13 times (plain).

### 2.3 (b) Did the 6 voices become different voices?

Measured on the converted clips with `microsoft/wavlm-base-plus-sv` x-vectors (centroids of 88 clips per voice; cosine distance; Seed-VC f0 shown, plain is the same within 0.02). x-vectors of 0.3 to 1 s isolated sounds are weak, so use the numbers only to compare voices with each other.

Distance between voice centroids (0 = same voice):

{dist}

- Mean distance among the 6 output voices: **{sp['f0']['mean_pairwise_dist_6_outputs']} (f0), {sp['plain']['mean_pairwise_dist_6_outputs']} (plain)**; among the 6 real VCTK speakers (full sentences) it is {sp['f0']['mean_pairwise_dist_6_real_targets_(full sentences)']}. Mean distance from the outputs to Alice: **{sp['f0']['mean_dist_output_to_alice']} (f0), {sp['plain']['mean_dist_output_to_alice']} (plain)**.
- A single clip is given to the right one of the 6 voices by the other clips of that voice: {sp['f0']['clip_assigned_to_own_voice_leave_one_out']} (f0) and {sp['plain']['clip_assigned_to_own_voice_leave_one_out']} (plain); chance is 1 in 6 (88 of 528). A clip is nearest to its own target's real recording in {sp['f0']['clip_nearest_real_target_is_own']} (f0).
- Pitch follows the target (table above), so the voices differ in pitch from 93 to 237 Hz.
- **No collapse, but the voices are not six independent voices.** By x-vector there are about three groups: {{p276, p299, Alice}} (distances 0.04 to 0.10: two of the six new voices add little beyond Alice), {{p225, p232, p334}} (0.05 to 0.13, a woman and two men in one group: the x-vector mostly sees what the converter keeps of the source), and the low man p345 on his own. The teacher's and the course voice themselves sit near p276/p299 and p225/p232 respectively.

### 2.4 (c) The key test: does the critic get better on a REAL held-out speaker?

Method (`scripts/critic_trial.py`, `scripts/summarize_critic.py`, `scripts/pooled_critic.py`): we have only two real speakers, so there are two folds. **A:** train on the course voice, test on the 41 real teacher takes. **B:** train on the teacher, test on the 23 real course clips of the sounds the teacher recorded. Converted clips in a fold come only from the training speaker's own clips, in 5 voices (p225, p276, p299, p232, p334; p345 held back), so nothing from the test speaker leaks. Training uses `critic/train_critic.py` (my copy, with a flag to skip its own validation loop; diff in `scripts/critic_patch/`) with the config fixed to the selected one (WavLM layer 10 + gate features + MLP) and a second one (WavLM layer 8 + gates + logistic regression). MLP runs have 5 seeds (the seed changes the start weights; the spread is big: sd 0.03 to 0.06 in top-1). Controls: real only; real only with 5 times more augmented copies (same number of training rows as real + converted); converted only.

Per fold, MLP config (mean over 5 seeds; "gained / lost" = real test clips that flipped, vs real only):

{open(os.path.join(V, 'results', 'critic_folds_mlp.md')).read().strip()}

Both folds pooled (64 real test clips; difference vs real only with a bootstrap over clips; both configs):

{R('critic_pooled.md')}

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
"""
open(os.path.join(V, "REPORT.md"), "w").write(txt)
print(len(txt.split("\n")), "lines")

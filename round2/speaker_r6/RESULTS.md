# Speaker round 6: where does "robotic" start?

**Nobody has listened to any round 6 clip.** Every number below is a machine score (frozen listener v6 / v4, signal measures). Only the owner's ear can say where a sound turns robotic. The page for that is `listen/index.html` (13 sounds, 171 rows, works from the file; page audio is gitignored). He saves `speaker_r6_review_<date>.json` into `round2/reviews/`.
Spark: `~/kamal/phonics-model/round2/speaker_r6/` (audio and weights stay there). Scripts: `scripts/`. Raw tables: `res/`.

## 1. The listening page (main deliverable)

13 sounds: p, b, g, t (stops), s, f, sh (fricatives), m, n, l (nasals, liquid), a, igh, o (vowels). They include sounds he ticked robotic in r4 (p, s, f, sh, l, a, b in tiny), sounds he marked correct (t, m, igh in Piper, o in tiny) and the two wrong ones (b, g).
Per sound, in the order he asked for: **1** real recording (human teacher take, else ReadingCraft; internal) - **2** the same recording through our vocoder only (copy-synthesis) - **3** a typical training clip in the model's voice (Alice, voice-converted; the clip whose length is closest to the median of that sound's Alice clips) - **4** that clip through the vocoder only - **5** tiny r5 - **6** Piper r5 recipe - **7a-7h** the new tries below. Every row has Correct / Close / Wrong, "robotic" and "background noise" ticks and a comment; real clips can be ticked too, so his baseline is known. Top line: "Tell me at which step it starts to sound robotic." No machine number is shown on the page, so they cannot lead his ear. Builder is the r4/r5 builder (autosave, download review).
The vocoder in steps 2 and 4 is the one inside the r5 export (`vocQ1.pt`, step 6999), with F0 taken from the clip; no gate.

## 2. Machine view of the same steps (47 sounds; real rows have 23 or 46)

Frozen listener v6 (big, verifier threshold = 10% of wrong clips pass). "x real" = median over sounds of measure / measure of the real clip of that sound (`scripts/measures6.py`; mel = 128-band, active frames within 30 dB of peak).

| step | v6 top-1 | v6 verifier ok | stops top-1 | gv_t x real | flux x real | crest_f x real | fine_f x real | F0 residual x real |
|---|---|---|---|---|---|---|---|---|
| 1 real human (23) | 0.70 | 0.83 | 6/6 | 1.03 | 0.89 | 1.05 | 1.02 | 0.80 |
| 1 real ReadingCraft (46) | 0.65 | 0.89 | 8/8 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |
| 2 real human via vocoder | 0.57 | 0.17 | 2/6 | 1.12 | 0.93 | 1.06 | 1.30 | 0.39 |
| 2 real ReadingCraft via vocoder | 0.57 | 0.43 | 7/8 | 1.03 | 1.08 | 0.99 | 1.14 | 0.58 |
| 3 typical training clip (Alice) | 0.53 | 0.53 | 6/8 | 1.10 | 1.15 | 1.01 | 1.08 | 0.92 |
| 4 training clip via vocoder | 0.45 | 0.34 | 6/8 | 1.16 | 1.23 | 0.96 | 1.26 | 0.55 |
| 5 tiny r5 | 0.40 | 0.19 | 4/8 | 1.02 | 1.06 | 0.91 | 1.34 | 0.57 |
| 6 Piper r5 | 0.40 | 0.43 | 5/8 | 0.92 | 0.87 | 0.93 | 0.99 | 1.18 |

Reading it (machine only): the verifier loses most at the vocoder step (real 0.83-0.89 -> 0.17-0.43) and again at the acoustic model (0.34-0.53 -> 0.19). The conversion step (real -> training clip, 0.89 -> 0.53) also costs. The training targets are not flat: their time variance and flux are 7-15% above real, F0 std is 1.38x real (r5 found 295 vs 146 cents) and they have more fine structure. After the vocoder, F0 micro-variation (residual after a 35 ms moving average) falls to 0.39-0.58x of real, and spectral fine structure rises to 1.14-1.30x (too periodic). Both effects are in tiny r5 (0.57x, 1.34x). This is exactly what the ear page can confirm or refute. The step order of the ear may differ from these numbers.

## 3. Is the model mel flatter than real? (job 2b)

Two places, two answers (`scripts/mel_flat_check.py`, `res/mel_flat_check.md`, flatness table `res/flat_report.md`):
- **At the mel stage, yes.** The acoustic model's predicted 80-mel has per-band time std 0.78x of the training clips it was taught from (0.79x upper half) and frame-to-frame roughness (second difference) 0.43x. Real-recording mode of the same model: 0.90x / 0.39x. It is an L1 regressor: it outputs the mean, not a realisation.
- **At the wave stage, no.** After the vocoder, the 128-mel time variance (gv_t) of tiny r5 is 1.02x real, flux 1.06x. The vocoder puts the roughness back. So "over-smoothed mel" is real but does not show as a flatter output. Piper is slightly flatter in time (gv_t 0.92x, flux 0.87x).
- Fixes tried (acoustic model fine-tuned from the r5 recipe on 1-2 k steps): global-variance loss alone (`r6gv`): mel std 0.84x; variance + small mel GAN with feature matching (`r6sharp`): 0.91x and roughness 0.56x. Machine listener got worse for the Alice version (v6 top-1 0.32 vs 0.40, verifier ok 0.15 vs 0.19). Real-only + sharp (`r6realsharp`): 0.93x, listener not worse (below). Whether sharper mel sounds less robotic is an ear question.

## 4. Candidates (job 2). Machine numbers on all 47 sounds; one clip per sound; differences under about 0.05 top-1 are noise

| row | what | v6 top-1 | v6 ok | v6 stops | v4 top-1 | v4 mean p | F0 residual x real | fine_f x real |
|---|---|---|---|---|---|---|---|---|
| t5 | tiny r5 (baseline, Alice) | 0.40 | 0.19 | 4/8 | 0.62 | 0.45 | 0.57 | 1.34 |
| t6ctl | control: v5c model in "real-recording" mode (ReadingCraft voice, no new training) | 0.32 | 0.15 | 5/8 | 0.49 | 0.37 | 0.27 | 1.35 |
| **7a** t6real | pretrained on everything, fine-tuned on real clips only (425 clips: 153 teacher / ReadingCraft / web, 272 Chaski; lr 2e-4, 2500 steps) | 0.38 | 0.21 | 6/8 | 0.57 | 0.43 | 0.24 | 1.36 |
| **7b** t6sharp | variance + GAN loss, all data, Alice | 0.32 | 0.15 | 6/8 | 0.60 | 0.39 | 0.53 | 1.40 |
| (not on page) t6gv | variance loss only | 0.30 | 0.17 | 5/8 | 0.64 | 0.44 | 0.49 | 1.41 |
| **7c** t6realsharp | real clips only + variance + GAN | **0.43** | **0.32** | 5/8 | 0.60 | 0.49 | 0.27 | 1.40 |
| **7d** t6jit20 | tiny r5 + pitch jitter (white noise 20 cents per frame on voiced F0, fixed seed) | 0.36 | 0.19 | 3/8 | 0.62 | 0.44 | 0.94 | 1.28 |
| **7e** t6rsjit | 7c + the same pitch jitter | 0.43 | 0.34 | 5/8 | 0.62 | 0.49 | 0.66 | 1.27 |
| piper_r5 | Piper r5 (baseline) | 0.40 | 0.43 | 5/8 | 0.72 | 0.59 | 1.18 | 0.99 |
| **7f** piper_n667 | noise_scale 0.667, noise_w 0.8, all sounds | 0.32 | 0.21 | 2/8 | 0.51 | 0.43 | 1.06 | 1.04 |
| **7g** piper_n40 | noise 0.4 / 0.5 | 0.45 | 0.38 | 4/8 | 0.68 | 0.55 | 1.10 | 1.02 |
| **7h** piper_bg2 | Piper retrained with real b and g (see 5) | 0.53 | 0.38 | 7/8 | 0.62 | 0.54 | 1.46 | 1.02 |

Findings:
- A found cause in our own recipe: r5 smoothed the F0 training targets over 15 frames to cut the wobble (295 -> 155 cents std, real 146). That removed the micro-variation too: residual 5.8 vs 11.6 cents real. Real-only fine-tuning makes it worse (0.24x). Adding 20 cents of fixed-seed jitter at synthesis brings it to 0.94x (r5) or 0.66x (7c) without touching the listener score. Fine structure (fine_f) stays 1.27-1.40x of real in every tiny row: the harmonic oscillator bank in the vocoder is too regular. That is a vocoder property, not changed here. Aspiration noise added on voiced frames (22 or 30 dB below) cut the listener score (top-1 0.28-0.30) and was dropped.
- Real-only fine-tune alone (7a) is not better than baseline on the machine listener; with the sharper-mel loss (7c) it is equal or better (v6 0.43 / ok 0.32 against 0.40 / 0.19; v4 0.60 against 0.62, noise). The real data is thin (2-6 non-Chaski clips per sound), so this model partly memorises those clips (the page's real references are in its training data). Identity changes from Alice to the ReadingCraft voice.
- Piper noise: 0.667 / 0.8 hurts the listener (stops 2 of 8 though all pass the r4 signal gate after up to 5 draws); 0.4 / 0.5 is neutral to slightly better on v6 and slightly worse on v4. Higher noise brings F0 micro-variation closer to real (residual 1.18 -> 1.06) and cuts the exaggerated F0 spread (2.24x -> 1.55x real). Piper's noise is not seedable in ONNX, so one draw per sound is not reproducible.
- Export rule (at least as good as r5 on the listener): only 7c / 7e pass. **`round2/speaker_tiny/export/final6/` = 7c** (fp16 4.79 MB, fp32 9.43 MB, ONNX, RTF 0.011, fp16 vs fp32 wave corr 1.00, defaults voice `rd_r001`, method `none`). Pitch jitter is not in the export (it needs a fixed noise table in the graph). **Warning: final6 is trained on ReadingCraft clips (internal only): do not publish or upload it.** It is a candidate for the ear, not a replacement for r5.

## 5. Piper b and g (job 3)

Chaski has b (6 clips) but no g; real b and g clips from the training split of the tiny data: b 9 (ReadingCraft 1, web 2, Chaski 6), g 4 (teacher 1, ReadingCraft 1, web 2). Added to the 261-clip Alice set, repeated 4x (`d3`, lr 3e-5, 1000 steps) or 12x (`d4`, lr 1e-4, 750 of 800 steps), warm-started from r2b step 4000 (`scripts/build_bg.py`).

| run | v6 p(b) | v6 p(g) | v6 top-1 all 47 | stops top-1 | b burst rise / voiced tail | g burst rise / tail |
|---|---|---|---|---|---|---|
| r5 recipe, base weights (noise 0) | 0.01 | 0.00 | 0.43 | 5/8 | 9 dB / 85 ms | 2 dB / 35 ms |
| d3 750 steps | 0.02 | 0.00 | 0.47 | 5/8 | | |
| d3 1000 steps | 0.02 | 0.01 | 0.40 | 4/8 | 21 dB / 70 ms | 17 dB / 35 ms |
| **d4 750 steps (7h)** | **0.73** | 0.02 | 0.53 | 7/8 | 17 dB / 30 ms | 9 dB / 0 ms |

b is fixed on the machine listener only with the stronger run (it heard "short u" before); g is not (still heard as "short e") even though its burst now exists. Side effects of d4 on other sounds (v6 p, r5 -> d4): ch 0.61 -> 0.11, a 0.48 -> 0.11, h 0.06 -> 0.60, ow 0.49 -> 0.86, i 0.03 -> 0.39; v4 top-1 fell 0.72 -> 0.62. Not exported (no int8 conversion, 63 MB fp32), not a finished fix. The retrained voice is mixed with other speakers' b/g clips.

## 6. Do the new measures separate his "robotic" ticks? (job 4; 188 ear rows, 99 ticks)

`scripts/corr_auc.py`, `res/corr_auc.md`. AUC = chance that a ticked clip has a larger measure than an unticked one (0.5 = chance). "strat" = mean of 4 AUCs (tiny / Piper x vowels / consonants) so model or class cannot fake it. Selected rows (permutation p for the top five rows below 0.005; 33 measures were tried, so the best few are optimistic):

| measure | AUC strat | 95% CI | direction |
|---|---|---|---|
| h4 (4-8 kHz vs 0-4 kHz level, voiced only; r4 measure) | 0.78 | 0.67-0.87 | more HF = ticked |
| dist_f0_std (how far the clip's F0 std is from the real clip of the same sound) | 0.74 | 0.67-0.83 | further = ticked |
| **crest_f (spectral peak minus median, dB; flat spectrum = low)** | 0.26 (= 0.74 reversed) | 0.18-0.34 | lower = ticked |
| dist_f0_micro (same for micro-variation) | 0.72 | 0.62-0.81 | |
| hnr | 0.33 (0.67) | 0.22-0.42 | lower = ticked |
| fine_f, jitter, shimmer, flux | 0.37 / 0.38 / 0.61 / 0.43 | 0.29-0.70 | weak (flux p 0.10) |
| gv_t (time variance) | 0.51 | 0.43-0.60 | none (p 0.81) |
| utmos (r5) | 0.51 | 0.42-0.60 | none (p 0.90) |

So **spectral flatness (crest_f) and pitch distance from real do carry some information about "robotic" and are better than chance; plain time variance does not**. But: (1) selected from 33 measures on 94+94 rows from one listener; (2) cross-validated by sound (`scripts/meter.py`), the best logistic combination gives AUC only **0.66-0.68 (CI 0.58-0.76)**; (3) the fitted meter scores real clips 0.40-0.47 and tiny r5 0.47, i.e. it does not tell a real recording from a synthetic one; (4) his ticks on real clips are unknown until this page is reviewed. Use: `crest_f` (works on every clip, no pitch needed) plus `dist_f0_std` as a relative progress meter between candidates, never as a pass/fail test. Meter score (mean P(robotic), `res/meter.md`): 7c 0.43, 7e 0.43, 7a 0.43, tiny r5 0.47, 7b 0.51, Piper r5 0.58, 7h 0.62, 7f 0.53, 7g 0.51. Re-fit it when his r6 ticks (including on real clips) arrive.

## What the numbers can and cannot say
- They cannot say a sound is natural or robotic. The listener agrees with his ear on "right sound" only weakly (r5: rho 0.48) and says nothing about "robotic". All rows are one clip per sound (Piper noise: one draw).
- Not verified: the ear verdicts on every row; whether the vocoder step (machine: biggest drop) is also where he hears robotic; whether pitch jitter or sharper mel help the ear; whether the real-only model keeps Alice-like identity (it does not: ReadingCraft voice); Piper b/g by ear; final6 on a phone.
- v6 top-1 on real clips is only 0.65-0.70 (threshold phone audio), so real clips are not at 1.0; read tiny and Piper against that ceiling.
- Training runs were short fine-tunes (1.5-4 k steps, about 3-8 min each on a shared GPU); no longer budgets, no repeats with other seeds.
- Spark was rebooted at about 11:55 while I was finishing aggregation; none of my jobs were running and no file was lost. I killed no process that is not mine (my wait loops had all ended).

## Files
`scripts/`: `make_sets.py` (clip sets, typical training clip, copy-synthesis), `measures6.py`, `flat_report.py`, `final_table.py`, `table_sets.py`, `corr_auc.py`, `meter.py`, `mel_flat_check.py`, `train_ac6.py` + `train6.sh` (init, real-only, variance, GAN), `synth6.py` (candidates, `--f0res`, `--aspir`), `piper_r6.py` (noise, stop gate), `build_bg.py` (Piper b/g data), `score6.py` (listener v6), `collect_r6.py` + `build_review_page.py` (page), `explore_data.py`, `say_example6.py`. `res/`: tables and per-clip numbers (no audio). Page: `listen/index.html`. Export: `round2/speaker_tiny/export/final6/` (not in git, internal data).

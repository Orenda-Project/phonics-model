# Phonics sound model: build plan

Date: 2026-12-11. Owner: Kamal. Status: plan only. Nothing is recorded, trained or listened to yet.

Sources for every fact in this file: `research/01-data.md` (data), `research/02-models.md` (models), `research/03-eval-and-evidence.md` (teacher rulings, gates, review). A tag like [01 s3] means "research file 01, section 3". Words used for every number:

- **ruling**: the teacher said it in a review.
- **source**: a research file cites a page for it.
- **measured**: someone measured it on our own files.
- **guess**: our estimate. It must be checked by the milestone that names it.
- **UNVERIFIED**: the research could not confirm it on a page.

---

## 1. The answer in one paragraph

**Scope (one statement, used everywhere).** The 46 English sounds in a voice we record are always played as hashed, teacher-approved clips (Plan 0). The model exists only for jobs clips cannot do: (1) new voices and accents, (2) blending c-a-t into cat, (3) sounds of any length, (4) Urdu next. A model output for a sound is shipped only as a hashed file after a blind review marks it Correct, and only where no recorded clip exists, or after it passes as well as the clip (section 2 rule).

We will ship the teacher's own recorded clips first (Plan 0), because for fixed sounds in a recorded voice a good recording beats any model (research 02 says "one voice"; extending that to two voices is our own reasoning). We found no open dataset of isolated phonics sounds (Kaggle not searched, so a miss is possible), so we record our own: the 46 course sounds plus "ure" (together all 44 phonemes, plus qu and x), 12 takes each, from 3 speakers, under the teacher's rules, plus blend chains (k...a...t, cat) and some read sentences. Open CC BY and CC0 speech (VCTK, LibriTTS-R if its licence conflict is resolved, Hi-Fi TTS) aligned with the Montreal Forced Aligner gives pretraining and blending data. An experiment (E0, about 3 days, a guess) then picks the model. Plan B fine-tunes Piper on phoneme ids: it is the fastest route, its code is GPL-3.0 (confirmed), and its file size is probably over 30 MB (unverified). Plan A is our own small model with given durations: phoneme id, duration, isolated flag, speaker and accent go in, and a small vocoder makes the sound. We think it can stay under 30 MB (about 7 MB at FP16 by our design arithmetic) and run as ONNX in the browser and on Android (untested). Urdu needs new symbols and an Urdu teacher's recordings.

---

## 2. Do we need a model at all?

Short answer: **not for the 44 sounds in two voices.** Clips win there [02 s0, s2].

| Need | Clips (Plan 0) | Model |
|---|---|---|
| 46 sounds, 1-3 recorded voices, English | Best. Exact teacher style, no runtime cost, tiny files | Can only tie the clips, never beat them |
| More voices or accents (UK, US, Pakistani English) | One recording session per voice | One model, a speaker or accent id. Voice conversion may do this with no model (section 6.4) |
| Blending c-a-t into "cat" | Gluing 3 clips sounds wrong, because sounds change next to each other [02 s3] | Yes. The model learns joined speech too |
| Held or shorter sounds on demand | Time-stretching works badly, worst on stops [02 s2] | Yes. Duration is an input |
| A new language (Urdu) | Record everything again | Add symbols to one shared table, then record less |
| A tiny generator in the app | n/a | Under 30 MB, offline |

**Plan 0 (the baseline): ship teacher clips.** Record the 46 course sounds with the teacher. Cut each clip, trim the silence, add 10 ms fades (guess) and set the level (peak -3 dBFS, active-part RMS about -20 dBFS, both guesses; LUFS is not used because clips under 0.4 s are shorter than one BS.1770 block, so the reading is unstable). The recipe is written in M0 (the earlier "existing recipe" was not found). The teacher approves them, then we ship. Plan 0 goes live in M1, before any model exists.

**Rule for every model:** in a voice that has recorded clips, a model output may replace a Plan 0 clip only if the blind review (section 8.2) marks it Correct **and** listeners do not pick the human clip as the only correct one. In a voice with no recordings (new voice or accent), approved model takes are shipped as hashed files. If a model cannot match Plan 0 on the 46 sounds, it does not ship. We retrain only for a named reason (more data, a fixed bug), never just in the hope that it improves.

---

## 3. Sound inventory (English)

The course uses 46 sound ids. Phonics Studio, the night-run takes and the review pages already use these ids (`phonics-studio-local/voices/uk/`). We keep them, so verdicts and clips line up.

The 44 phonemes are 24 consonants and 20 vowels. The course covers 43 of them: "ure" /ʊə/ is not taught [03 s1.3]. The course has two ids for UK /ɔː/ (aw-au, r-or), which are different sounds in US English. It adds qu and x as combined sounds. That gives 24 + 20 + 2 = 46 ids. We also record "ure" as an optional 47th item, so the full 44 phonemes exist in the data.

Class comes from the teacher's rulings [03 s1.2]. The teacher said stops are "short" and continuants are "NOT 1-1.5 s". The numbers (0.4-0.5 s, 0.65-0.8 s) are research 03's summary of the human clips and ReadingCraft, not words the teacher said ("summary"). Research 03 measured ReadingCraft p at 0.37 s and short-a at 0.50 s, outside those bands, so the gate bands in section 8.1 are wider. "Ext" means we applied a ruling to a sound the teacher did not mention. The teacher must confirm these.

| sid | IPA UK | IPA US | Class | Target length | Example word | Teacher notes |
|---|---|---|---|---|---|---|
| stop-p | p | p | stop | 0.4-0.5 s (summary) | pig | "pha", short breathy release, not "puh" |
| stop-b | b | b | stop | 0.4-0.5 s | bat | "bhah" |
| stop-t | t | t | stop | 0.4-0.5 s | tap | short "tu", NOT "two" |
| stop-d | d | d | stop | 0.4-0.5 s | dog | "dha" |
| stop-ck | k | k | stop | 0.4-0.5 s | kit | "khu" (c, k, ck share it) |
| stop-g | ɡ | ɡ | stop | 0.4-0.5 s | gap | "gha" |
| stop-j | dʒ | dʒ | stop-like | 0.4-0.5 s | jam | short "ja" |
| digraph-ch | tʃ | tʃ | stop-like | 0.4-0.5 s | chip | "chu", no audible h |
| cons-w | w | w | stop-like (ruling lists it with stops) | 0.4-0.5 s | wet | "wah" |
| cons-y | j | j | not ruled | guess: like w | yes | ask the teacher |
| extra-qu | kw | kw | combo | 0.4-0.5 s | queen | qu = kw, "khwa" |
| extra-x | ks | ks | combo | 0.4-0.5 s | box | "ks", no "uu" |
| cons-f | f | f | continuant | 0.65-0.8 s (summary) | fan | passed review 1 |
| cons-s | s | s | continuant | 0.65-0.8 s | sun | passed review 1 |
| digraph-sh | ʃ | ʃ | continuant | 0.65-0.8 s | ship | passed review 1 |
| digraph-th-quiet | θ | θ | continuant | 0.65-0.8 s | thin | |
| cons-v | v | v | voiced fricative | 0.65-0.8 s | van | pure buzz, no vowel after (ruling) |
| cons-z | z | z | voiced fricative | 0.65-0.8 s | zip | pure buzz, no vowel after (ruling) |
| digraph-th-voiced | ð | ð | voiced fricative (ext) | 0.65-0.8 s | feather | example word is our pick (no research file mentions it); buzz rule is ext |
| digraph-zh | ʒ | ʒ | voiced fricative (ext) | 0.65-0.8 s | treasure | Kokoro cannot say it [03 s1.3] |
| cons-h | h | h | h | 0.35-0.6 s (guess) | hat | breath only (ruling) |
| cons-m | m | m | continuant | 0.65-0.8 s | map | |
| cons-n | n | n | continuant | 0.65-0.8 s | net | |
| digraph-ng | ŋ | ŋ | continuant | 0.65-0.8 s | ring | |
| cons-l | l | l | continuant | 0.65-0.8 s | leg | "al" or "ul" (ruling) |
| cons-r | ɹ | ɹ | continuant | 0.65-0.8 s | red | |
| short-a | æ | æ | vowel | 0.65-0.8 s | cat | |
| short-e | e | ɛ | vowel | 0.65-0.8 s | bed | |
| short-i | ɪ | ɪ | vowel | 0.65-0.8 s | pin | |
| short-o | ɒ | ɑ | vowel | 0.65-0.8 s | hot | UK o = /ɒ/ (ruling) |
| short-u | ʌ | ʌ | vowel | 0.65-0.8 s | cup | |
| short-oo | ʊ | ʊ | vowel | 0.65-0.8 s | book | |
| long-a | eɪ | eɪ | vowel (diphthong) | 0.65-0.8 s | rain | ey = long a (ruling) |
| long-e | iː | i | vowel | 0.65-0.8 s | seed | |
| long-i | aɪ | aɪ | vowel (diphthong) | 0.65-0.8 s | kite | |
| long-o | əʊ | oʊ | vowel (diphthong) | 0.65-0.8 s | boat | |
| long-oo | uː | u | vowel | 0.65-0.8 s | moon | |
| aw-au | ɔː | ɔ | vowel | 0.65-0.8 s | saw | |
| oi-oy | ɔɪ | ɔɪ | vowel (diphthong) | 0.65-0.8 s | coin | |
| ow-ou | aʊ | aʊ | vowel (diphthong) | 0.65-0.8 s | cow | |
| r-ar | ɑː | ɑɹ | vowel | 0.65-0.8 s | car | |
| r-or | ɔː | ɔɹ | vowel | 0.65-0.8 s | fork | |
| r-er | ɜː | ɝ | vowel | 0.65-0.8 s | bird | |
| r-ear | ɪə | ɪɹ | vowel (diphthong) | 0.65-0.8 s | ear | |
| r-air | eə | ɛɹ | vowel (diphthong) | 0.65-0.8 s | hair | |
| schwa | ə | ə | vowel | 0.65-0.8 s (guess, schwa may need shorter) | sofa (last sound) | |
| r-ure (optional) | ʊə | ʊɹ | vowel (diphthong) | 0.65-0.8 s | cure | not taught in the course |

Rules for every item (ruling): never the letter name, no lead-in, not a word, one clip = one sound. Long holds of 1-1.5 s are wrong ("robotic", "like an engine").

Example words follow the teacher's rule: no high-frequency words (this, that, what, which, when, were...) as sound examples [memory: teacher review]. The voiced th example "feather" is also our pick. The teacher checks all example words in M1.

Known conflict [03 s1.2]: reading science says "no schwa on stops". The teacher wants a short breathy release on stops. They agree only if the release is a breath, not a clear "uh". The human clips the teacher approves are the real definition.

---

## 4. Data plan

### 4.1 What we already own

Every path below starts at `~/Documents/free_work/sound-garden-refs/` unless it starts with `~`.

| Asset | Path | Facts | May we train on it? |
|---|---|---|---|
| Human teacher letter clips ("AK2", staff recording) | `human-ak2/` | 24 letter clips (no J, no Z), about 30 word clips, 44.1 kHz mp3. The letter clips run 1.2-3.8 s because the sound is said about twice (research 03 s1.4). | Kamal approved PUBLIC use 2026-12-10. Consent to **model training** and to use for gate calibration is not on record: open item for Kamal (M0). As delivered, they are not single takes. They must be cut, then re-checked by the teacher, before any use. Until then, not even for gates |
| Split human clips | `phonics-studio-local/rc/human-*.mp3` | about 25 single sounds + word clips | same as AK2 |
| `taleemabad-english-phonics/` | (folder at base) | same file names as human-ak2 except one (Book.mp3). Probably the same set (I compared names only, not audio) | same as AK2 |
| ReadingCraft clips | `readingcraft-local/` | 47 clips, mean 0.57 s, 44.1 kHz (measured) | **NO.** Treated as copyrighted (Kamal's instruction; the terms were not read). Private comparison listening by reviewers only. Never played to the people who record. Never train, never ship |
| Jugnu clips | `jugnu-baseline/` | 23 TTS letter sounds, known wrong (schwa tail, 0.6-1.0 s stops) | No training. Use as known-wrong controls in listening tests |
| Night-run takes | `phonics-studio-local/voices/{uk,us}/` (base as above) and spark `~/kamal/sound-garden-night` | 46 sounds x 2 best takes per model, UK and US woman voice. The manifest says "NOT a verdict" | Not as training targets. Use as negatives and as gate test material |
| Teacher-approved synthetic UK set | files not found [03 s1.4] | 34 of 46 approved in review 3 | Only after each generating model's licence is checked (UNVERIFIED). Mark as synthetic, give it low weight, never evaluate on it |
| Spelling research | `tts-spellings/KAMAL_RESEARCH.md` | spelling + IPA + Kokoro G2P check for 44 sounds | Mapping and letter-name traps |
| Urdu letter clips | `taleemabad-urdu-letter-sounds/` | 36 mp3, about 1.8-2.6 s each, 76.6 s total (measured today). **Nobody has checked whether they are sounds or letter names.** Owner and licence not confirmed | Not until M9 checks the content and the rights |
| Review tool | `phonics-studio-local/` (Voice Check page, localhost:8791; our description of it) | marks Correct/Wrong per sound | Extend for blind review (M0) |

### 4.2 Recording protocol: "OIS-EN v1" (our own isolated-sound set)

We found no open isolated phonics dataset [01 s2] (Kaggle not searched; a 15-minute Kaggle search is M0 step 4b). This set is the only data we know that matches the target [01 s6]. Everything else supports it.

**Speakers**

| Code | Who | Accent | When | Notes |
|---|---|---|---|---|
| spk01 | the teacher, or a phonics teacher the teacher trusts | UK, woman | M1 | The teacher chose a British woman's voice for the course (ruling) |
| spk02 | a US-trained phonics teacher | US, woman | M3 | Kamal asked for a separate US set |
| spk03 | any careful speaker the teacher has trained | any, man | M3 | Speaker variety for the model. Optional for Plan 0 |

Speakers are adults only. We do not record children, and this plan has no child recordings and no child playtests. Any child work needs a separate consent step owned by Kamal first (safeguarding is out of scope [01 s7]). Only speaker codes go in the repo. Names, consent forms and contact details stay outside the repo.

**Consent (before the first take):** a written form per speaker. It has separate tick boxes for: recording; training models; shipping clips and model output in apps; and open release of the dataset (off unless ticked; a named speaker's voice is never released without that box). It includes a rights assignment. **Withdrawal path:** the speaker can withdraw by telling Kamal. Within 14 days (guess) we delete that speaker's raw clips, derived clips and manifests lines from spark and backups, drop them from the next training run, and mark shipped hashed takes from that voice for removal at the next release. Models already trained on the voice are retrained without it at the next planned retrain, and the form says so plainly. Kamal provides the form text and owns the legal check of its wording (open item, M0 (c)).

**Equipment and room** (from [01 s3]; these are the research author's suggestions, not a standard)

| Item | Setting |
|---|---|
| Mic | large-diaphragm condenser or a decent USB mic, pop filter, about 15 cm away, slightly off-axis so p and b do not pop |
| Room | very quiet, no echo; soft furnishing helps. Noise floor below -60 dBFS |
| Format | 48 kHz, 24-bit, mono WAV, no processing, no noise reduction. The recording page asks the browser for `echoCancellation:false, noiseSuppression:false, autoGainControl:false, channelCount:1, sampleRate:48000`, captures raw float samples with an AudioWorklet, and writes the 24-bit WAV header itself. If the browser refuses these, record with `arecord -f S24_3LE -r 48000 -c 1` instead |
| Level | peaks around -6 dBFS; never clip |
| Room tone | record 10 s of silence at the start of each session (file `..._roomtone_00.wav`) |
| Reference | the speaker may hear only the teacher's own approved clips (or AK2 once cut and consented) on **closed headphones** before a take. The reference must never leak into the mic. ReadingCraft is never played to people who record: imitating a copyrighted recording would put its expression into our data |

**Blocks per speaker** (amounts are guesses based on [01 s3]; M2 and M4 measure whether they are enough)

| Block | Content | Takes | Clean audio (estimate) |
|---|---|---|---|
| A. Isolated sounds | 46 course sounds + optional ure | 12 per sound | 46 x 12 x 0.6 s = about 5.5 min (0.6 s is near the 0.57 s ReadingCraft mean) |
| B. Blend chains | 40 short decodable words (CVC, CCVC and vowel-team), said in the style the teacher rules before sitting 2 (default: "k ... a ... t, cat" in one file) | 2 per word | 40 x 2 x about 4 s = about 5.3 min |
| C. Read sentences | about 150 short decodable sentences that our builder writes (owned by Kamal's team, released CC0 by us, so no outside licence). They use the Block B words and course words and no high-frequency-word sound examples | once | 15-20 min (guess). Gives the speaker's own joined speech for blending and for a Piper fine-tune |

Total clean audio per speaker: about 26-31 min. That is near the 30-minute figure the voice-adaptation papers use [01 s3]. Those papers adapt a voice on normal sentences. No paper measures how much data a model needs to learn isolated sounds. Our real data need is **unknown until M2 and M4 measure it**.

Session length (guess, at about 8 s per take): sitting 1 = Block A takes 1-5 = 230 takes, about 30-40 min (this alone is the E0 data and the Plan 0 data). Sitting 2 = Block A takes 6-12 (322 takes) + B (80 takes) + C = about 75 min; split into two sittings if the speaker tires. Counts above are prompts. The ladder file gives 3 clips, so a continuant gives up to 14 clips from 12 prompts.

**Take plan for Block A** (from [01 s3], adjusted to the teacher's lengths)

| Class | 12 takes per sound |
|---|---|
| Continuants, vowels, voiced fricatives | 6 normal (0.65-0.8 s), 2 short (about 0.45 s), 1 longer (about 1.0 s, labelled `long`; for Plan A length control only, never shipped, never used in Plan B because Piper has no duration input and the teacher called 1-1.5 s holds robotic), 1 rising pitch, 1 falling pitch, 1 "ladder" file of 3 repeats ("sss, sss, sss", cut into 3 clips later) |
| Stops, stop-like, combos | 8 normal (0.4-0.5 s), 2 soft, 2 clear. Never held |
| h | 8 normal, 2 soft, 2 clear. Breath only |

Prompt card for every take: the big grapheme and "should say /x/ as in <word>". This is the same plain style as the review pages (ruling). No jargon.

**Blend words for Block B** (our picks, a mix of CVC, CCVC and vowel-team words; the teacher checks them; no high-frequency words): cat, map, sun, pig, hot, bed, cup, dog, fan, van, zip, net, leg, red, wet, yes, jam, hat, kit, tap, gap, rug, mop, fox, box, ship, chip, thin, ring, moon, seed, rain, boat, coin, stop, frog, spin, clap, drum, crab. Hold out 10 of these (cat, ship, stop, sun, map, frog, chip, boat, rain, fox) as the blend test set. They are used in tests only. The 10 new test words for M6 are: bag, pen, lip, bus, tin, flag, plum, sheep, leaf, toad (our picks; the teacher checks them in M1, and they are not recorded as Block B).

**Recording tool:** a small web page (`tools/record/`) built in M0. It steps through the prompt list, shows the card, records 48 kHz WAV and saves each file with the right name. The speaker never types a file name. A re-record button overwrites only the current take.

**File naming** (ASCII only, no IPA in file names)

```
<lang>_<speaker>_<sid>_<block>_<take:02d>_<variant>.wav
en_spk01_cons-s_A_03_norm.wav
en_spk01_stop-p_A_09_soft.wav
en_spk01_cons-s_A_12_ladder.wav        (cut later into ..._ladder-1/-2/-3)
en_spk01_blend-cat_B_01_seg.wav
en_spk01_sent-0042_C_01_read.wav
en_spk01_roomtone_00.wav
```

Variants: `norm`, `short`, `long`, `rise`, `fall`, `soft`, `clear`, `ladder`, `seg` (blend chain), `read` (sentence).

**Labels: one JSON object per clip in `data/manifests/<lang>_ois.jsonl`**

```json
{
  "clip_id": "en_spk01_cons-s_A_03_norm",
  "path": "audio/en/spk01/en_spk01_cons-s_A_03_norm.wav",
  "sha256": "…",
  "lang": "en",
  "speaker": "spk01",
  "accent": "uk",
  "voice_sex": "f",
  "sid": "cons-s",
  "ipa": ["s"],
  "class": "continuant",
  "block": "A",
  "mode": "iso",
  "variant": "norm",
  "take": 3,
  "text": null,
  "phones": [{"ipa": "s", "start_s": 0.000, "end_s": 0.712, "mode": "iso"}],
  "trim": {"start_s": 0.081, "end_s": 0.793},
  "dur_s": 0.712,
  "sr": 48000, "bits": 24, "peak_dbfs": -6.4, "active_rms_dbfs": -22.0,
  "source": "own_recording",
  "derived_from": null,
  "licence": "own, consent C-spk01",
  "consent_id": "C-spk01",
  "session": "S1", "recorded_at": "(date set at recording)", "mic": "...", "room_tone": "en_spk01_roomtone_00",
  "split": "train",
  "gates": {"version": "g1", "passed": true, "fails": []},
  "review": {"round": "R01", "status": "accepted",
             "verdicts": [{"rater": "L1", "verdict": "correct", "note": ""},
                          {"rater": "L2", "verdict": "correct", "note": ""}]},
  "notes": ""
}
```

Field rules:

| Field | Values |
|---|---|
| `mode` | `iso` (sound said alone, teacher style), `seg` (a chain of iso sounds with pauses), `word` (joined speech: the blended word, sentences, corpus speech), `context_cut` (a phone cut from joined speech; never labelled `iso`) |
| `source` | `own_recording`, `corpus:<name>`, `synthetic:<model>`, `vc:<model>`, `aug:<method>` |
| `derived_from` | the parent `clip_id` for every augmented or converted clip |
| `split` | `train`, `val`, `test`, `heldout_speaker`. Test clips are never augmented |
| `review.status` | `pending`, `accepted`, `rejected`. Only `accepted` clips train or ship |
| `rater` | a listener code (L1, L2...). Never a name |

Splits: per speaker and sound, take 2 normal takes for `test` and 1 for `val`. Pick them at random with a fixed seed, before any training. For speaker generalisation, spk03 can be held out as `heldout_speaker` in one M4 run.

**Review step (every clip, before it is used)**

1. Machine gates run first (section 8.1). A failed clip is not deleted. It gets `gates.passed=false`, and the listener still hears it in round R01 so we learn whether the gates are right.
2. The teacher hears every Block A clip on the review page. Big letter, "should say /x/ as in word", one Correct/Wrong, an optional note. Reject on: a letter name, a lead-in, an added vowel on a continuant, a vowel tail on v/z, voicing on h, a clear "uh" on a stop, clicks, clipping or room noise.
3. A second listener reviews the `test` split at least.
4. If a sound has fewer than 8 accepted takes (guess), re-record it in the next sitting.
5. Verdicts go into the manifest and into `reviews/R01/<accent>.jsonl` (one path rule everywhere: `reviews/<round>/<accent>.jsonl`). The earlier review verdicts were lost in a scratchpad [03 s1.3]. This time they live in the repo.

Review time: about 5 s per clip, so about 46 min per speaker for Block A (guess).

### 4.3 Open corpora (pretraining, alignment, blending)

Cut phones are not teacher sounds [01 s1]. Joined speech bends each sound toward its neighbours, stops lose their burst, lengths are 50-100 ms, and vowels shrink to schwa. These corpora teach the model what joined speech sounds like (`mode=word`). They also give many voices and accents, and data for the critic recogniser.

| Corpus | Size | Licence (status) | Use | Amount we take |
|---|---|---|---|---|
| VCTK | about 44 h, 109-110 speakers, many UK accents | CC BY 4.0 (from a third-party mirror; **not confirmed on the official Edinburgh page**, check in M0) | stage 1 pretrain; UK accents; VC target voices | all (44 h) |
| LibriTTS-R | about 585 h, 2,456 speakers, US-leaning | CC BY 4.0 on OpenSLR (checked by a critic) and the HF card header; **the HF BibTeX field says CC BY-NC-ND (checked): conflict, resolve in M0. Nothing is downloaded or trained on until M0 resolves it** | stage 1 pretrain | 100 h subset (guess), only if resolved; else VCTK + Hi-Fi TTS only |
| Hi-Fi TTS | about 291.6 h, 10 speakers, 44.1 kHz, US | CC BY 4.0 | clean voices; vocoder training | 2-4 speakers, about 40 h (guess) |
| Common Phone | 116.5 h, 11,246 speakers, 6 languages, IPA TextGrids | CC0 + Common Voice terms (do not identify speakers) | train or check the critic phone recogniser; not TTS targets (mixed mics: our guess) | as needed |
| MFA English (US) ARPA model | aligner | model CC BY 4.0; dictionary licence UNVERIFIED | durations for joined speech | tool |
| MFA UK English dictionary | aligner | availability and licence UNVERIFIED | UK alignments | check in M0 |

Resample everything to the model rate (22.05 kHz mono, section 6.1). Align with MFA. Store TextGrids next to the audio. Write `mode=word` manifest lines with `phones` filled from the alignment.

Blends: aligned word pairs from these corpora (for example the /k/-/æ/ join in a real word) are closer to a blend target than glued clips [01 s1]. Use them in M6.

### 4.4 Forbidden sources (reference listening only, or not at all)

| Source | Why | Allowed use |
|---|---|---|
| ReadingCraft | treated as copyrighted (terms not read) | private comparison listening by reviewers only. Never played to recording speakers, never train, never ship, never public |
| Seeing Speech (Glasgow) | site bans AI training and machine learning without written consent; STAR is CC BY-NC-ND | none (write to them only if we truly need it) |
| UCLA Phonetics Lab Archive, UCLA phonetics teaching site audio | non-commercial; audio owners cannot grant permission | none |
| IPA Handbook audio | licensed to the IPA by its authors | none |
| Iowa "Sounds of Speech" | paid app, no terms found | none |
| Ohio State IPA English charts | CC BY-NC (snippet, UNVERIFIED) | none |
| Jolly Phonics, Twinkl, Yoto and other commercial phonics audio | all rights reserved | listening only, never copied |
| TIMIT, Buckeye, L2-ARCTIC, MyST, CSLU sets | research or non-commercial licences | none, unless a licence is bought (Kamal's call) |
| Lingua Libre and CC BY-SA Commons files | share-alike on a trained model is unsettled | not in the core model |
| ElevenLabs, Chatterbox, Fish S2-Pro, IndexTTS2, CosyVoice3, Kokoro outputs | each model's terms UNVERIFIED | not in training until each licence is checked |

Allowed as small sanity references: Wikimedia Commons IPA clips under CC0 or CC BY only. Skip any Commons clip whose description says it comes from the UCLA archive or any other forbidden source (the file licence may not show the NC terms). Log every file's licence, author and origin line in `data/commons_refs.tsv`.

### 4.5 Augmentation

| Method | Rule | Evidence |
|---|---|---|
| Pitch shift | within +/-2 semitones (guess); bigger shifts change formants | [01 s4] |
| Tempo or length change | continuants and vowels only, within +/-15% (guess). Never stretch stops | [01 s4], [02 s2] |
| Noise and room | only on the **input** side when training the critic recogniser. Never on TTS targets | [01 s4] |
| Voice conversion of teacher clips | only via M8, and only clips that pass the teacher review | [01 s4]; VC may "repair" our isolated sounds into speech |
| Approved synthetic clips | labelled `synthetic:<model>`, sample weight 0.25 (guess), never in val or test | [01 s4] |

Hard rules: every augmented clip has `derived_from`. Augmentation never touches `test`, `val` or `heldout_speaker`. Augmented clips never appear in a review round, unless that round is testing the augmentation itself.

### 4.6 Datasheet stub (copy to `data/DATASHEET.md` in M1 and fill in)

| Question | Answer so far |
|---|---|
| Why was it made? | We found no open dataset of isolated phonics sounds [01 s2]. Needed to train and test a phonics sound model |
| What is in it? | per speaker: 46 course sounds (+ure) x 12 takes, 40 blend chains x 2, 15-20 min sentences; room tone |
| How many speakers and accents? | target 3: UK woman, US woman, a man (any accent). Adults only |
| Language, labels, labellers | English (v1), Urdu planned; schema in 4.2; the teacher + one more listener as codes L1, L2 |
| How was it collected? | protocol OIS-EN v1, our recording page, 48 kHz/24-bit mono WAV |
| Processing | raw kept. Derived: trimmed, 10 ms fades (guess), peak -3 dBFS and active-part RMS about -20 dBFS (guesses), resampled to 22.05 kHz |
| Splits | train / val / test by take, fixed seed; optional held-out speaker |
| Known limits | few speakers; teacher's style (UK phonics school); stop release follows the teacher's ruling, not a universal standard |
| Personal data | voices are personal data. No names in files or repo. Consent forms are stored outside the repo |
| Licence of the data | TBD by Kamal (own use only, or open release, for example CC BY 4.0). Open release of a named speaker's voice needs that speaker's separate tick box |
| Stored, maintained | spark `~/kamal/phonics-model/data/` + one backup (Kamal picks; not in git). New speakers = OIS-EN v2; verdict rounds are appended, never edited |

---

### 4.7 Video harvest route and the two data tiers (added 2026-12-11, Kamal's idea)

Full review: [research/04-video-harvest-route.md](research/04-video-harvest-route.md). Not yet through a critic.

Phonics videos are the only large source of teacher-style isolated sounds. We harvest them on spark
(audio only, cut by VAD, label from title and on-screen text, filter, teacher approves per channel).
Every clip carries a `tier` label:

| Tier | Sources | Used for |
|---|---|---|
| `clean` | OIS-EN v1 (4.2), Taleemabad's own videos, Creative Commons videos, channels with written permission, open corpora (4.3) | The shipped model |
| `research` | Other harvested video, ReadingCraft clips | Internal experiments on spark only: E0 feasibility, data-need curve, the sound checker. Weights and clips never leave spark |

Rules: the shipped model trains from `clean` data only. Fine-tuning a `research` model on clean data
does not make it clean. No third-party download starts before Kamal's go and a row in `sources.csv`.
Section 4.4 still holds for anything shipped. The harvest does not replace the teacher recording,
which stays the quality anchor and the test set. A 1-day pilot on three channels (one Taleemabad-owned)
runs before any scaling.

## 5. Repo layout (built in M0)

```
phonics-model/
  README.md  PLAN.md  research/
  inventory/en.tsv              # sid, ipa_uk, ipa_us, class, target_ms, example, notes
  inventory/symbols.tsv         # id, ipa, langs, kind (phone|special)
  tools/record/                 # recording page (static HTML + JS)
  tools/prep/                   # trim, loudness, resample, cut ladders, MFA wrappers, manifest writer
  eval/gates.py                 # automatic rejectors (section 8.1)
  eval/calibrate.py             # tunes gate thresholds on accepted spk01 takes (M1, after R01)
  eval/review/                  # blind review page (extends Voice Check)
  models/a_tiny/                # Plan A code, configs/
  models/b_piper/               # Plan B scripts, pinned piper1-gpl commit
  reviews/R01/ ...              # verdict files, rater codes only
  exports/                      # ONNX files + model cards (small; LFS if needed)
  data/manifests/  data/DATASHEET.md
  .gitignore                    # *.wav *.mp3 *.flac data/audio/ runs/ ckpt/
```

Audio and checkpoints live on spark under `~/kamal/phonics-model/`. Git holds code, manifests, verdicts and small exports.

---

## 6. Model plan

### 6.1 Shared contract (Plan A and Plan B)

**Input:** a list of tokens. Each token has:

| Field | Type | Notes |
|---|---|---|
| `ph` | symbol name in JSON (`s`, `æ`, `<sil_long>`); integer id in ONNX and training | the app maps name to id with `inventory/symbols.tsv`. IPA-based; 0 = pad, 1 = `<sil_short>`, 2 = `<sil_long>`, 3-9 reserved |
| `dur_ms` | int or null | given length. Null = use the class default (iso) or the duration predictor (word) |
| `mode` | `iso` or `word` | per token, so one call can mix a segmented chain and the blended word |
| `pitch` | optional: `flat`, `rise`, `fall` or an F0 curve | default flat |

Plus, per call: `speaker` (id), `accent` (uk, us, later pk, ur), `lang` (en, ur).

**Output:** mono waveform, 22.05 kHz, float32 in the range -1 to 1.

Why 22.05 kHz: it keeps energy up to about 11 kHz, which /s/ and /ʃ/ need (16 kHz would cut /s/ hard). It also matches the Piper medium checkpoint we checked (its config says sample_rate 22050), so A and B can share the prepared data.

**Class defaults for `iso` when `dur_ms` is null** (from ReadingCraft and teacher lengths; the defaults themselves are guesses): stop 450 ms, stop-like and combo 480 ms, h 470 ms, continuant and vowel 720 ms.

Example calls:

```json
{"speaker": "spk01", "accent": "uk", "lang": "en",
 "tokens": [{"ph": "s", "mode": "iso", "dur_ms": 720}]}

{"speaker": "spk01", "accent": "uk", "lang": "en",
 "tokens": [{"ph": "k", "mode": "iso"}, {"ph": "<sil_long>"},
            {"ph": "æ", "mode": "iso"}, {"ph": "<sil_long>"},
            {"ph": "t", "mode": "iso"}, {"ph": "<sil_long>"},
            {"ph": "k", "mode": "word"}, {"ph": "æ", "mode": "word"}, {"ph": "t", "mode": "word"}]}
```

**Symbol table, extensible to Urdu:** ids 10-79 = English (the 44 phonemes + US variants ɑ, ɛ, i, u, ɔ, oʊ, ɝ, ɑɹ, ɔɹ, ɪɹ, ɛɹ, ʊɹ). Ids 80-255 = later languages. Urdu needs sounds English lacks: aspirated stops, retroflexes and nasalised vowels [01 s5]. Take the exact Urdu list from PHOIBLE and the MFA Urdu dictionary in M9, then confirm it with an Urdu teacher. In `iso` mode, qu and x are recorded items with their own symbols (`kw`, `ks`), as the course teaches them. In `word` mode they are written as token pairs (k w, k s), which also tests joining.

**Size and speed budget** (file size = parameters x bytes per parameter: FP32 = 4 B, FP16 = 2 B)

| Part | Budget | Basis |
|---|---|---|
| Acoustic model | cap 10 MB at FP16, so **at most 5 M params**. Our design (6.2) is about 2.5 M params = about 5 MB | tiny-voca: 4.5 M x 4 B = 18 MB of weights, file 21.4 MB, so about 9 MB at FP16 [02 s1]. TinyTTS 1.6 M = about 3.4 MB FP16 |
| Vocoder | cap 15 MB at FP16, so at most 7.5 M params. A HiFi-GAN V2-like one is about 0.9 M = about 1.8 MB (count from memory, UNVERIFIED; count it in M4) | guess |
| Total, Plan A | **under 30 MB** (given by Kamal). Our design: about 3.4 M params = about 7 MB at FP16 | our arithmetic, untested |
| Total, Plan B | a Piper medium voice is probably about 60 MB as ONNX FP32 (from memory, UNVERIFIED; E0 measures it). That is over 30 MB. Plan B ships only if FP16 or int8 gets it under 30 MB and it still passes listening, or Kamal lifts the cap for it. Otherwise it is a research tool | memory |
| Reference caveats | tiny-voca was trained from scratch on 17.6 h of synthetic speech from another TTS model (the same licence question as section 4.4). TinyTTS training code is not public and its 53x real-time figure is self-reported [02 s1] | source |
| Runtime library | measured in M7 and reported; no budget set | unknown |
| Speed | RTF = time to make the audio / length of the audio, median of 20 runs after 3 warm-up runs, 1 CPU thread, on the test device. Target RTF under 0.3 and under 150 ms to first audio for a 0.5 s sound (guesses; device not chosen). HiFi-GAN-class vocoders cost about 26-28 billion MACs per second of audio in the ONNX study [02 s4.1] (variant not stated), so the target may fail. M7 measures it | guess + source |
| Browser | onnxruntime-web (WASM), offline | project rule: nothing leaves the device |
| Fallback | pre-render and cache the approved iso takes (46 x a few variants). Call the model only for blends, lengths and new voices | [02 s4.1] |

Quantisation: FP16 first. Int8 only if the FP16 files are over 30 MB, and only after a listening test, because users reported int8 problems with KittenTTS [02 s4.5].

### 6.2 Plan A: our own small model with given durations (preferred design)

Why: we give the length of every sound, so there is no learned alignment that can break on a one-sound input. That alignment failure is the main suspected cause of the bad lone sounds seen in other models [02 s0, s1]. It stays small, and Urdu only needs more symbols. Cost: we write and debug it. Everything here is our own design, not a published recipe [02 s4]. **Every number below is a starting guess unless a source is named. M4 replaces guesses with measured values.**

**Audio and features**

| Item | Setting |
|---|---|
| Audio | 22.05 kHz mono float, from the 48 kHz raw files |
| Mel | 80 bins, n_fft 1024, win 1024, hop 256 (11.6 ms), fmin 0, fmax 11025, natural-log mel clipped at 1e-5, then normalised with a global mean and std computed on the training set |
| Pitch | parselmouth `to_pitch_ac`, step 11.6 ms, floor 70 Hz, ceiling 600 Hz; log F0, z-scored per speaker; unvoiced frames = 0 plus a voiced flag |
| Energy | L2 norm of each frame's STFT magnitudes |
| Frames per iso token | `round(dur_ms / 1000 x 22050 / 256)`; for training clips, the trimmed take length |
| Feature file | `feats/<clip_id>.npz`: `ph` [T], `mode` [T], `dur_frames` [T] (ints), `mel` [80,F], `f0` [F], `voiced` [F], `energy` [F], plus speaker, accent and lang ids |

**Acoustic model** (hidden size 128; about 2.5 M params: embeddings 0.04 M, encoder 4 x 0.26 M, decoder 4 x 0.26 M, three predictors 0.3 M, projections 0.03 M)

| Part | Design |
|---|---|
| Embeddings | symbol embedding 256 x 128; mode embedding 2 x 128 (added per token) |
| Encoder | 4 blocks. Each: LayerNorm, self-attention (4 heads, sinusoidal positions), conv FFN (Conv1d 128 to 256 kernel 5, ReLU, Conv1d 256 to 128 kernel 1), dropout 0.1, residuals |
| Conditioning | speaker embedding 64 (up to 16 speakers), accent 8, lang 8; concatenated, Linear to 128, added to every encoder output |
| Variance adaptor | duration predictor (2 x Conv1d k3, 128 ch, LayerNorm, dropout 0.5, Linear to 1, log domain), trained on `word` tokens only. **Iso tokens use the given duration: no predictor, no duration loss.** Pitch and energy predictors have the same shape and run at frame level after the length regulator. Their values (predicted or given) enter through Conv1d(1 to 128, k9) and are added. The `pitch` input: `flat` = the speaker's mean log F0; `rise` / `fall` = a straight line of +3 / -3 semitones across the token (guess) |
| Length regulator | repeat each token vector for its frame count |
| Decoder | 4 blocks like the encoder, then Linear 128 to 80 |

**Vocoder:** HiFi-GAN V2-like generator: upsample rates 8, 8, 4 (product 256 = hop), kernels 16, 16, 4, initial channels 128, resblock type 1 with kernels 3, 7, 11 and dilations 1, 3, 5. Discriminators: multi-period and multi-scale, as in HiFi-GAN. We write `vocoder.py` ourselves or copy the official HiFi-GAN code (licence UNVERIFIED, M0). Not Vocos: its ONNX export is about 47 B MACs per second of audio vs 1.35 B in PyTorch [02 s4.1].

**Losses**

| Model | Loss |
|---|---|
| Acoustic | `1.0 x L1(mel)` + `0.1 x MSE(log F0, voiced frames)` + `0.1 x MSE(energy)` + `0.1 x MSE(log duration, word tokens only)`. **Onset and offset weighting:** the first and last 4 frames of each iso token count 3x in the mel L1, so stop bursts are not averaged away |
| Vocoder | HiFi-GAN standard: least-squares GAN loss + 2 x feature matching + 45 x mel L1 (weights from the HiFi-GAN paper, from memory) |

**Optimiser and batches**

| Model | Setting |
|---|---|
| Acoustic | AdamW (betas 0.9, 0.98; weight decay 0.01), peak lr 5e-4, 4,000 warm-up steps, cosine decay to 1e-5, batch 32 clips (bucketed by length), grad clip 1.0, FP32 |
| Vocoder | AdamW (betas 0.8, 0.99), lr 2e-4, decay 0.999 per epoch, batch 16, random 8,192-sample segments |
| Mixing | in stages A3 and A4, OIS clips are 20-30% of each batch [02 s4.4]; the sampler reads `mode`, `source` and `sample_weight` from the manifest; only `review.status=accepted` OIS clips are used |

**Training stages** (step counts and ratios are guesses)

| Stage | Data | Steps | Purpose | Check before the next stage |
|---|---|---|---|---|
| A0 prep | corpora + OIS | n/a | resample 22.05 kHz, MFA align, mel, F0, energy, feature files | 100 random alignments look right in Praat |
| A1 pretrain | VCTK + Hi-Fi TTS (+ LibriTTS-R only if M0 cleared it), `mode=word` | 150-200k | a working joined-speech model | sentences intelligible; val mel loss flat |
| A2 vocoder | same audio + OIS, ground-truth mels | 300-500k | clean waveforms, incl. bursts and hiss | copy-synthesis of human iso clips passes gates and sounds right to Kamal |
| A3 mixed | A1 data + OIS Block A (`iso`) + Block B and C (`seg`, `word`) + `context_cut` slices | 50k | learns "said alone" vs "cut from a word" | iso test takes pass gates |
| A4 per-voice fine-tune | one speaker's OIS + 10% replay of A1 data | 5-20k | each voice's teacher style | review round (M4) |
| A5 vocoder fine-tune | A4 predicted mels to real audio | 50-100k | removes mel mismatch | listening |
| A6 export | n/a | n/a | `acoustic.onnx` + `vocoder.onnx`, FP16 | ONNX mel matches PyTorch: mean abs diff under 1e-3 (guess) |

**Training repo layout** (`models/a_tiny/`, run with `PYTHONPATH=models/a_tiny`)

```
configs/{prep,a1_pretrain,a2_vocoder,a3_mixed,a4_voice,a5_vocoder_ft}.yaml
a_tiny/data.py (manifest -> features, bucketed weighted sampler)  model.py (encoder, conditioning,
variance adaptor, length regulator, decoder)  vocoder.py (generator + discriminators)  losses.py
a_tiny/prep.py  train_acoustic.py  train_vocoder.py  synth.py  export.py
tests/  (shape tests, one-token overfit test, ONNX parity test)
```

The one-token overfit test comes first: with 5 iso clips of one sound, the model must reach near-zero mel loss in under 2,000 steps (guess), or the design is broken. Every run writes `runs/<date>-<stage>-<tag>/` with the config, git commit, data manifest hash, TensorBoard logs and checkpoints.

```
cd ~/kamal/phonics-model && source .venv-a/bin/activate
python -m a_tiny.prep --manifests data/manifests/*.jsonl --out feats/
python -m a_tiny.train_acoustic --config models/a_tiny/configs/a1_pretrain.yaml   # then a3, a4 with --init <previous>/last.ckpt
python -m a_tiny.train_vocoder --config models/a_tiny/configs/a2_vocoder.yaml     # then a5
python -m a_tiny.synth --ckpt runs/<a4>/best.ckpt --voc runs/<a5>/best.ckpt --set eval/sets/iso46.json --takes 5 --out out/<tag>/
python -m a_tiny.export --ckpt runs/<a4>/best.ckpt --vocoder runs/<a5>/best.ckpt --fp16 --out exports/<tag>/
```

Open choice for M4: hop 256 makes a 60 ms burst only about 5 frames. Try hop 128 if stops blur (upsample rates 8, 4, 4).

ONNX graph inputs: `ph` int64 [1,T], `frames` int64 [1,T], `mode` int64 [1,T], `speaker` int64 [1], `accent` int64 [1], `lang` int64 [1], optional `pitch` float32 [1,T]. Output: `mel` float32 [1,80,F]. If the length regulator does not export cleanly [02 s4.5], split the graph into `encoder.onnx` and `decoder.onnx` and repeat the vectors in app code.

### 6.3 Plan B: Piper fine-tune on phoneme ids (fastest route to a model)

Why: it is the only small phoneme-input TTS with a written fine-tune recipe and ONNX export [02 s1, s5]. Risks: the alignment step (MAS) on a one-token input has never been tested (UNVERIFIED); there is no per-sound length control, only a global length scale; the code is **GPL-3.0** (confirmed on the repo page); the voice file is probably over 30 MB (section 6.1).

**Source of this recipe.** The commands below come from the raw guide `docs/TRAINING.md` of `OHF-Voice/piper1-gpl` (read in full on 2026-12-11; research 02 had only a summary). Pin the commit in step 1 and re-read the guide at that commit. The checkpoint folder was listed through the Hugging Face API the same day. **What the guide does not say:** it says phoneme ids are used "exactly as specified", but not whether we must add the start (`^`), end (`$`) and pad (`_`) ids ourselves, and it says nothing about one-token inputs. E0 step 1 finds this out by reading the pinned code (`src/piper_tts/train/vits/dataset.py`) and running a 20-step test. The CSV below adds `^`, `_` and `$` ids by hand (the usual Piper layout; UNVERIFIED for this mode).

```
# 1. install (apt needs sudo; if there is none, ask Kamal)
sudo apt-get install -y build-essential cmake ninja-build
mkdir -p ~/kamal/phonics-model/ext && cd ~/kamal/phonics-model/ext
git clone https://github.com/OHF-voice/piper1-gpl.git && cd piper1-gpl
git rev-parse HEAD > ../piper1-gpl.commit        # the pinned commit; later: git checkout <it>
python3 -m venv .venv && source .venv/bin/activate
python3 -m pip install -e '.[train]' huggingface_hub
./build_monotonic_align.sh
python3 setup.py build_ext --inplace             # the guide: needed when running from the repo

# 2. base checkpoint (listed 2026-12-11: 849,329,588 bytes, sample_rate 22050, num_symbols 256, needs Piper 1.5+)
mkdir -p ~/kamal/phonics-model/ckpt && cd ~/kamal/phonics-model/ckpt
python3 -c "from huggingface_hub import hf_hub_download as d; [print(d('rhasspy/piper-checkpoints', f, repo_type='dataset', local_dir='.')) for f in ['en/en_GB/alba/medium/epoch=999-step=376000.ckpt','en/en_GB/alba/medium/config.json']]"

# 3. phoneme map: reuse the checkpoint's own ids so the warm start keeps its meaning
mkdir -p ~/kamal/phonics-model/models/b_piper && cd ~/kamal/phonics-model
python3 -c "import json; m=json.load(open('ckpt/en/en_GB/alba/medium/config.json'))['phoneme_id_map']; json.dump({k:v[0] for k,v in m.items()}, open('models/b_piper/phonemes.json','w'), ensure_ascii=False, indent=1)"
```

Step 4, our script `models/b_piper/make_csv.py` writes the data:

- Audio: `sox in.wav -r 22050 -b 16 out.wav` into `data/piper/spk01/wavs/` (mono, 22.05 kHz).
- `data/piper/spk01/metadata.csv`, delimiter `|`, one row per clip, three columns `file|text|ids` (format from the guide), ids separated by spaces.
- Iso clip: `en_spk01_cons-s_A_03_norm.wav|cons-s|1 0 <X> 0 <id of s> 0 2`. `<X>` is the id of the symbol `X`, which exists in the checkpoint's map and is our "iso" marker (picked because it looks rare; UNVERIFIED that it is unused). Each `sid` maps to a list of map ids through `models/b_piper/sid_to_ids.tsv`, built from `inventory/en.tsv`. The map has no ids for `dʒ`, `tʃ`, `əʊ`, `ɪə`, `eə`, `ʊə`, so these are written as two ids (`d ʒ`, `t ʃ`, `ə ʊ` ...), and `iː` is `i ː`. It does have `eɪ aɪ aʊ oʊ ɔɪ`.
- Block B (`seg`, `word`) and Block C rows: ids come from `espeak-ng -q --ipa=3 -v en-gb "<text>"`, mapped through `phonemes.json`. Segmented chains put the iso marker and a space id (3) between sounds.
- Only `review.status=accepted` clips, without `long`, `rise` and `fall` variants, and only spk01 for the first run.

```
# 5. train (every flag is from the guide; 2,000 epochs is its figure for under 5 h of audio)
cd ~/kamal/phonics-model/ext/piper1-gpl && source .venv/bin/activate
python3 -m piper_tts.train fit \
  --data.voice_name en_GB-phonics-spk01 \
  --data.dataset_type phoneme_ids \
  --data.num_symbols 256 \
  --data.phonemes_path ~/kamal/phonics-model/models/b_piper/phonemes.json \
  --data.csv_path ~/kamal/phonics-model/data/piper/spk01/metadata.csv \
  --data.audio_dir ~/kamal/phonics-model/data/piper/spk01/wavs/ \
  --data.espeak_voice en-gb \
  --data.cache_dir ~/kamal/phonics-model/data/piper/spk01/cache/ \
  --data.config_path ~/kamal/phonics-model/runs/b_spk01/en_GB-phonics-spk01-medium.onnx.json \
  --data.batch_size 32 \
  --model.sample_rate 22050 \
  --model.warmstart_ckpt "$HOME/kamal/phonics-model/ckpt/en/en_GB/alba/medium/epoch=999-step=376000.ckpt" \
  --trainer.max_epochs 2000 \
  --trainer.default_root_dir ~/kamal/phonics-model/runs/b_spk01
```

- `--trainer.max_epochs` must be set, or the learning rate decays far too slowly (guide). The guide's time: about 9 s plus 4 s per hour of audio per epoch on an H100. Spark speed is unknown. E0 times the first 5 epochs and sets the epoch count to what fits in about 8 h (at least 300; guess), and reports it.
- Pitfall: `val_mos` (UTMOS) "barely notices a wrong phoneme". Judge by listening only. The trainer logs "vocoder passes"; a warning below about 150 means more epochs or less data.
- Checkpoints land in `runs/b_spk01/lightning_logs/version_N/checkpoints/` (`last.ckpt`, the best 5 by `val_mel`, the best 5 by `val_mos`). With the annealed schedule, start with `last.ckpt` and compare it by ear with the best `val_mel` one (guide).

```
# 7. export (the guide: rename to <language>-<name>-medium.onnx, with the training JSON beside it)
mkdir -p ~/kamal/phonics-model/exports/b_spk01
python3 -m piper_tts.train.export_onnx \
  --checkpoint ~/kamal/phonics-model/runs/b_spk01/lightning_logs/version_0/checkpoints/last.ckpt \
  --output-file ~/kamal/phonics-model/exports/b_spk01/en_GB-phonics-spk01-medium.onnx
cp ~/kamal/phonics-model/runs/b_spk01/en_GB-phonics-spk01-medium.onnx.json ~/kamal/phonics-model/exports/b_spk01/
ls -l ~/kamal/phonics-model/exports/b_spk01/        # record the real size
```

To make one sound, feed the ONNX the id list from the CSV. The ONNX input names (from memory: `input`, `input_lengths`, `scales`) are UNVERIFIED. E0 prints `onnx.load(f).graph.input` and writes them in `models/b_piper/NOTES.md`.

**Licence chain (M0):** the base checkpoint's model card says CC BY 4.0 data and a Hi-Fi TTS base. If any link of that chain turns out to be non-commercial or unknown, Plan B is a research tool only. GPL question for M0: does shipping the trained ONNX file with our own runtime put the app under GPL? The research could not answer this (UNVERIFIED). Owner: Kamal; the builder writes a one-page question for him. If the answer is "yes, and that is a problem", Plan B stays a research tool and Plan A is the shipped model.

### 6.4 Side route: voice conversion (new voices with no shipped model)

Run offline on spark: convert accepted teacher clips into other voices, then ship only the converted clips that the teacher approves. Candidates: kNN-VC, Seed-VC (licences UNVERIFIED). kNN-VC needs at least about 30 s of target speech for phoneme coverage [01 s4]. Target voices: VCTK speakers (CC BY 4.0) or our own speakers.

Risk: VC models were trained on speech. They may smear stops, turn hiss into a whisper, blur vowels, or add a vowel [02 s2]. We found no test of them on isolated sounds. VC is one arm of E0 (section 7), and M8 if it passes.

### 6.5 Where it trains: spark

- `ssh spark`. It is the team's GPU box (GB10, 121 GB, from memory notes). Work **only** in `~/kamal/`.
- **Check load before every job:** `nvidia-smi`, `uptime`, `who`. If someone else's job is using the GPU heavily, do not start a big run. Wait, or ask Kamal.
- The GB10 has an ARM CPU (general knowledge; confirm with `uname -m` in M0). Check that torch, onnxruntime, MFA and Piper's monotonic_align build on aarch64 before planning around them.
- Run long jobs under `tmux` or `nohup` with a log file in `runs/`. Note the start time and the expected end time in the run folder.
- Throughput on spark is unknown [02 s4.5]. E0 measures steps per second. No schedule in this plan depends on a number we have not measured.

---

> **Corrections from the mechanics test (2026-12-11):** see `experiments/e0-mech/REPORT.md` for all nine.
> The flag is `--data.dataset_type`. Add `--data.trim_silence false` for isolated clips. The CSV must
> carry the `^ _ $` ids itself. The run crashes after epoch 1 unless Piper's UTMOS scorer can load; on
> spark use the `TORCH_HOME` workaround in `experiments/e0-mech/train.sh`. ONNX inputs are `input`,
> `input_lengths`, `scales` (no `sid`).

## 7. The cheapest decisive experiment first (E0, about 3 days)

**Question:** can any route make a clean, right-length, isolated sound from a single phoneme input? This decides Plan B, Plan A, VC or clips only.

**Order (nothing here needs a later milestone):** M1 sitting 1 is recorded, reviewed (R01) and used to calibrate the gates (gates v1). Only then does E0 start.

**Inputs:** spk01 sitting 1, accepted takes (Block A takes 1-5 for the 46 sounds, 230 takes, about 30-40 min of recording). Before sitting 1 exists, the arms may be plumbing-tested on 1 h of one Hi-Fi TTS speaker (CC BY 4.0). That test checks that the commands run. It decides nothing.

**Step 1 (day 1, before any arm):** answer the two Piper unknowns from section 6.3 (do we add `^`, `_`, `$` ids ourselves; does a one-token item train without a MAS error) by reading the pinned code and running a 20-step test. Write the answer in `models/b_piper/NOTES.md`. If a one-token item crashes the trainer, arm P is "failed: cannot train", and E0 goes on without it.

**Test sounds (12, covering every class):** stop-p, stop-t, stop-ck, stop-b, cons-s, digraph-sh, cons-v, cons-z, cons-m, cons-l, cons-h, short-a. **Test blends (5):** cat, ship, stop, map, sun. Blends need joined speech; arms P and D get it from a small Hi-Fi TTS or VCTK sentence set, since Block B and C do not exist yet.

**Arms**

| Arm | What | Day |
|---|---|---|
| P (Piper) | section 6.3 steps 1-7 on the takes + the small joined-speech set; then feed a single phoneme id | 1-2 |
| V (voice conversion) | kNN-VC and Seed-VC: convert the takes into one CC BY target voice (at least 30 s of its speech). Licences checked in M0 first | 1 (offline, in parallel) |
| D (given durations) | **starts from a pretrained checkpoint.** An open FastSpeech2-style model with a pretrained HiFi-GAN, both with licences checked in M0, fine-tuned on the takes with given durations (iso duration = trimmed take length). If M0 finds no licensed pretrained checkpoint, arm D is not run. Then E0 judges P, V and H only, and Plan A goes into M4 without an E0 test (written in the report as a known gap). Training from scratch on a few minutes of takes is not tried: section 12 item 11 says it would memorise | 2-3 |
| H (human, baseline) | the takes themselves (Plan 0) | n/a |

**Measures:** 12 sounds x 3 takes per arm, plus 5 blends for P and D. Item count: P 41, D 41, V 36, H 36 = 154, plus 3 duplicates and 3 Jugnu known-wrong clips = **160 items**. Also record Piper's training loss and alignment plots for one-token items, and the spark speed (epochs or steps per second) for every arm.

**Judging:** machine gates v1 first (section 8.1). Then blind listening on the review page, arms mixed in random order, the human take hidden among them. About 160 items at about 7 s each is about 20 min per listener (guess). **Listeners that exist:** the teacher (decides) and Kamal as a second, non-expert listener. Kamal is not phonics-trained. His "Wrong" counts as a reject flag. His "Correct" never approves anything alone. **Stated limit:** E0 has only one trained listener, so its pass is a go or no-go for more work, not an approval. The two-trained-listener rule (section 8.2) starts at M4.

**Pass rule for an arm** (thresholds are guesses, fixed before anyone listens):

- the teacher marks 10 or more of the 12 sounds Correct on at least 2 of 3 takes, and Kamal marks Wrong on at most 2 of those 10;
- zero letter names (Whisper and the teacher's ear);
- 90% or more of takes inside the class length band (section 8.1 gate 1);
- for P and D only: the teacher hears 3 or more of the 5 blends as the right word.

**Decision**

| Result | Do this |
|---|---|
| P passes | Plan B is the first model (M4), but only if the size and GPL checks (6.1, 6.3) allow shipping it. Keep Plan A for Urdu and length control. If they block shipping: Plan A anyway |
| P fails, D passes | Plan A (M4) |
| P fails and D fails or was not run | Clips only (Plan 0) for now. If both ran: record the full 12 takes (M3) and run E0 once more. If both fail again, stop model work and report. If D was not run, go to M4 with Plan A untested at one token and say so |
| V passes (same 10 of 12 rule) | New voices come from VC + clips (M8). M8 still needs the full per-voice bar (M8 pass rule). The model is needed only for blending, length and Urdu |
| Any arm is judged worse than H on most sounds | That arm does not ship, whatever else it passes |

Output: `experiments/E0/REPORT.md` with the verdict table, the decision, the real Piper file size and the spark speed numbers. Nobody claims a pass before the listening is done.

---

## 8. Evaluation

### 8.1 Automatic gates: rejectors only

No published tool is shown to judge an isolated phone well [03 s2.1]. Our own best machine judge reached 58% top-1 on child phone audio [03 s1.5]. So machines may **reject**, never approve.

Calibration rule: thresholds are tuned only on accepted spk01 OIS takes (so calibration happens in M1 after review R01, never before; AK2 joins only after cutting, teacher re-check and consent). Gates v0 = the starting guesses below; gates v1 = after calibration. **Method:** for each numeric gate, set the limit at the smallest or largest value seen on accepted takes, widened by 10% (guess); write `eval/gates.json`; report how many Jugnu and night-run known-wrong clips each gate catches. If a gate rejects an accepted human clip, the gate is wrong. Fix the gate, not the clip. Gate versions are recorded in the manifest (`gates.version`).

Gate order (from [03 s2.1]; starting thresholds are guesses):

| # | Gate | Starting threshold (guess) | On fail |
|---|---|---|---|
| 1 | Length after trim | stops 0.30-0.55 s; continuants 0.55-0.90 s; h 0.35-0.60 s | reject |
| 2 | Edges | leading silence under 80 ms; ends in a decay, not a cut; peak -3 dBFS or lower; active-part RMS about -20 dBFS (not LUFS: stops are shorter than one LUFS block) | reject |
| 3 | One segment | energy envelope has one main segment; no second syllable or second burst | reject |
| 4 | Stops | burst present; release shorter than 40% of the clip | reject |
| 5 | Voicing | voiced sounds: F0 in more than 85% of voiced frames, HNR above about 5 dB. Unvoiced: little periodicity | reject |
| 6 | v, z (and ext: ð, ʒ) | buzz all the way; no stable vowel-like F1/F2 tail; frication above about 3 kHz | reject |
| 7 | Fricative spectrum | s: centre of gravity well above 4 kHz; sh: about 2.5-4 kHz (general phonetics, UNVERIFIED) | reject |
| 8 | Vowels | F1/F2 inside the windows measured on our own accepted clips of the same accent (not textbook US values) | reject |
| 9 | h | no F0, broadband noise, no vowel formants | reject |
| 10 | Letter name | Whisper + a wav2vec2 espeak IPA pass: any letter name ("ɛs", "biː", "diː"...) or real word | reject, zero tolerance |
| 11 | Phone recogniser | target IPA in the top 3. **Only if** M1 shows the recogniser's top-1 on accepted spk01 takes is 60% or more; otherwise it is only a garbage detector | reject |
| 12 | Closeness | embedding distance to the same sound's accepted human takes lies inside the range seen among accepted takes | flag only (ranking) |

Whisper rules: "heard a letter name" = fail. "Heard nothing" = inconclusive, not a pass. Whisper cannot hear hisses or buzzes, and it invents words on short clips [03 s2.1].

Tools: parselmouth (Praat) or librosa for gates 1-9; Whisper for 10; for 11 the first candidate is `facebook/wav2vec2-lv-60-espeak-cv-ft` (id from memory, UNVERIFIED: M0 checks it exists; ZIPA or POWSM are fallbacks). Licences UNVERIFIED; evaluation use only.

### 8.2 The real gate: blind review by the teacher

From [03 s2.2] and the teacher's page rules:

1. **Items:** every sound, per accent and per voice. Big letter, "should say /x/ as in <word>", one play button, **Correct / Wrong**, an optional note. No jargon. The source is hidden.
2. **Takes:** the model makes 5 takes per sound; gates keep the best 2-3; listeners hear those. A sound is approved when the chosen take is Correct for every listener. **We ship the approved take file (hashed), not "the model".**
3. **Blind A/B against a human reference** where one exists (OIS test takes; AK2 once cut and consented; ReadingCraft for reviewers only, never played to the people who record): random order, "which is correct / both / neither".
4. **Listeners:** at least 2 trained listeners: the teacher plus one more teacher or a phonetically trained person. They vote independently and never see each other's votes. Any disagreement = reject (or a third listener decides).
5. **Controls in every round:** 3-4 duplicate items and 3-4 known-wrong clips (Jugnu). If a listener marks a known-wrong clip Correct, that listener's votes for the round are dropped.
6. **Agreement:** report Cohen's kappa for 2 listeners (target 0.7 or more, guess).
7. **Records:** `reviews/<round>/<accent>.jsonl`, one line per vote: round, accent, voice, sid, take sha256, rater code, verdict, note, time.
8. **Regression:** at every release, also generate 5 fresh random takes per sound and review them (same sample as row 5 of section 8.4). A model that is right only some of the time is not done.

### 8.3 Blending evaluation (M6)

The 10 held-out blend words (section 4.2) + 10 new decodable words, per voice. Each item is the segmented chain followed by the blended word. Listeners answer two questions: "Does it end with the word <word>?" (Correct/Wrong) and "Are the separate sounds right?" (Correct/Wrong). Same listener rules as 8.2.

### 8.4 Definition of done (model v1)

| # | Criterion | Target | Basis |
|---|---|---|---|
| 1 | UK woman voice | **46/46 items Correct**, 2 listeners agree | ruling defines "Correct". Research 03 wrote 44/44 and 440 clips; we count 46 ids (44 phonemes + qu + x) and 460 clips on purpose (34/46 with TTS today) |
| 2 | US woman voice | 46/46 Correct, a US-trained listener + the teacher | Kamal's request |
| 3 | Letter names | **0** in 5 takes x 46 sounds x 2 accents (460 clips), by Whisper AND a human listen | ruling |
| 4 | Lead-in or tail | none in any take: no letter name before, no stutter, no second syllable | ruling |
| 5 | Repeatability | at least 4 of 5 random takes per sound Correct | guess |
| 6 | Stop length | 0.30-0.55 s, release is a breath, not a full vowel | summary 0.4-0.5 s (section 3); band is a guess |
| 7 | Continuant length | 0.55-0.90 s | summary 0.65-0.8 s (section 3); band is a guess |
| 8 | v, z | pure buzz; gate 6 passes on 100% of takes | ruling |
| 9 | h | breath only; no voicing in 100% of takes | ruling |
| 10 | All gates | 100% of shipped takes pass gates 1-11 | guess thresholds, tuned on human clips |
| 11 | Blind A/B vs human | model take Correct on every sound with a human reference; the human clip is not picked as the only correct one | design |
| 12 | Listener agreement | kappa 0.7 or more | guess |
| 13 | Blending | 18 of 20 test blends heard as the right word, per voice | guess |
| 14 | Size | under 30 MB for model + vocoder | Kamal's requirement |
| 15 | Speed | RTF (defined in 6.1) under 0.3 on the cheapest test Android; under 150 ms to first audio for a 0.5 s sound | guess |
| 16 | Offline | runs in the browser (onnxruntime-web) and on the device with no network | project rule |
| 17 | Clean data | no ReadingCraft in training; every training clip's licence is logged in the manifest | legal |
| 18 | Child check | not part of this plan. A child playtest needs a separate consent and safeguarding step owned by Kamal first | Kamal |
| 19 | Release control | shipped takes hashed; any change is heard again by the teacher | process |

Rows 1-4 are the product. Rows 5-19 prove it stays right.

---

## 9. Milestones

Effort numbers are guesses for one builder agent plus spark time. "Needs Kamal" lists everything only Kamal can do or approve.

### M0. Set up and check licences

- **Goal:** the repo, tools and spark are ready. Every blocking licence question has an answer or a written "unknown".
- **Inputs:** research files; AK2 and split human clips; night-run takes; Jugnu clips.
- **Steps:**
  1. Create the section 5 layout, `.gitignore` (audio, checkpoints), and `inventory/en.tsv` + `symbols.tsv` from section 3.
  2. On spark: `uname -m`, `nvidia-smi`, free disk. Create `~/kamal/phonics-model/`. Make `.venv-a` and install torch, onnxruntime, parselmouth, librosa, MFA, Whisper and the wav2vec2 espeak model. Log versions in `ENV.md`.
  3. Run steps 1-3 of section 6.3 (install Piper at a pinned commit, build it, download the base checkpoint, write `phonemes.json`). Install needs sudo for apt. If spark has none, ask Kamal.
  4. Read the licence pages and fill section 11: the LibriTTS-R conflict, VCTK (official page), Hi-Fi TTS, the MFA dictionaries (US and UK), the Piper base checkpoint chain, HiFi-GAN, kNN-VC, Seed-VC, and the FastSpeech2 implementation and pretrained checkpoint for E0. Step 4b: a 15-minute Kaggle search for an isolated-phoneme dataset.
  5. Cut AK2 letter clips into single takes by hand (they are 1.2-3.8 s with the sound said about twice). An earlier automatic split failed on F, P, M and U [03 s1.4]. Load them as `source=own_recording`, `review.status=pending`. Review R00: the teacher re-checks the 24 cut clips (about 5 min). Until R00 is done and Kamal has answered the consent question, they are used for nothing.
  6. Write `eval/gates.py` (gates v0, section 8.1) and `eval/calibrate.py`. Run v0 on the Jugnu and night-run takes and report how many known-wrong clips each gate catches. **Calibration itself happens in M1**, after the first accepted takes exist.
  7. Build the recording page (`tools/record/`; check the browser's `getSettings()` shows echo cancellation, noise suppression and auto gain off) and the blind review page (`eval/review/`: random order, hidden source, controls, 2 raters, kappa). Write the Plan 0 processing recipe (trim, fades, level; section 2).
- **Outputs:** repo skeleton, `ENV.md`, `inventory/*.tsv`, filled licence table, `eval/gates.py` + `eval/GATES-REPORT.md` (v0), `tools/record/`, `eval/review/`, Piper built.
- **Pass/fail:** gates v0 run and report; they catch at least half of the Jugnu clips (guess); Piper builds on spark; the recording page saves a correctly named WAV that `soxi` reports as 48000 Hz, 24-bit, 1 channel.
- **Effort:** 2-3 days (guess).
- **Needs Kamal (he owns every item here):** (a) the GPL question for Plan B (accept "Plan A ships", or take it to someone who can answer); (b) whether the AK2 speaker consents to training and calibration use; (c) whether the dataset and repo will be public, plus the legal check of the consent form text; (d) the review-3 list of 12 unapproved UK sounds, if he remembers it (the file is lost); (e) a go to use spark; (f) the VC licence decision once the builder has read the pages.

### M1. Record spk01, ship Plan 0

- **Goal:** a full teacher-approved UK clip set (Plan 0) and the first OIS data.
- **Inputs:** recording page, prompt list, consent form, mic.
- **Steps:** sitting 1 = Block A takes 1-5 → trim and level → gates v0 → teacher review R01 → **calibrate the gates on the accepted takes (gates v1) and measure the phone recogniser's top-1 on them (decides gate 11)** → pick one approved take per sound → Plan 0 release candidate. Before sitting 2 the teacher rules on blend style (segmented with pauses, or continuous) and checks the example words and blend words; Block B is recorded in that style. Sitting 2 = takes 6-12 + Block B + Block C → gates v1 → review R02. Fill `data/DATASHEET.md`. A sound with no Correct take after R01 is re-recorded in sitting 2 and re-reviewed.
- **Outputs:** `data/audio/en/spk01/` (on spark), `data/manifests/en_ois.jsonl`, `reviews/R01`, `reviews/R02`, `plan0/uk/<sid>.mp3` + hashes.
- **Pass/fail:** all 46 sounds have at least one take the teacher marked Correct (Plan 0 done); 8 or more accepted takes per sound after sitting 2.
- **Effort:** sittings of about 40 min and about 75 min + about 1.5 h of review time + 1 day of processing (guesses; timing in section 4.2).
- **Needs Kamal:** book the teacher (or the speaker the teacher picks); a signed consent form; a mic if we have none (price not researched); the consent form text; the blend-style ruling (with the teacher); a go to ship Plan 0 clips in the course.

### M2. E0: the decisive experiment

- **Goal:** choose Plan B, Plan A, VC or clips only (section 7).
- **Inputs:** M1 sitting 1 accepted takes and gates v1, spark, the M0 tools. Starts only after R01 and calibration.
- **Steps:** section 7: step 1, then arms P, V, D; gates v1; one blind listening round; write the report.
- **Outputs:** `experiments/E0/REPORT.md`, output clips, `reviews/E0/`.
- **Pass/fail:** the section 7 rule, applied as written.
- **Effort:** about 3 days + about 20 min of listening per listener (guesses).
- **Needs Kamal:** about 20 min of the teacher's listening + his own 20 min (as a second, non-expert listener).

### M3. Full English dataset

- **Goal:** OIS-EN v1 complete (3 speakers) + corpora aligned.
- **Inputs:** protocol 4.2; VCTK, LibriTTS-R subset, Hi-Fi TTS subset; MFA.
- **Steps:** record spk02 (US) and spk03 with the same two sittings (consent form first); review every clip; download VCTK and Hi-Fi TTS to spark (LibriTTS-R only if M0 resolved its licence conflict as CC BY; otherwise skip it), resample, align with MFA, write `mode=word` manifests; spot-check 100 alignments; cut `context_cut` slices.
- **Outputs:** `en_ois.jsonl` (3 speakers), `en_corpus.jsonl`, alignment spot-check notes, a datasheet update.
- **Pass/fail:** 8 or more accepted takes per sound per speaker; 95% or more of corpus files aligned (guess); no forbidden source in any manifest (script check on `source` and `licence`).
- **Effort:** 1 week, including speaker scheduling (guess).
- **Needs Kamal:** find the US speaker and the male speaker (Kamal owns the search); signed consent forms; about 1.5 h of review time per speaker (teacher or another trained listener).

### M4. Model v1, UK voice

- **Goal:** the chosen plan (A or B) makes the 46 UK sounds well enough to pass review.
- **Inputs:** M2 decision; M3 data.
- **Steps (Plan A):** stages A0-A6 (section 6.2). Run a learning curve: train A4 with 3, 6 and 12 takes per sound and gate the outputs. This answers "how much data is enough", which no paper answers. **(Plan B):** section 6.3 with the full spk01 data. Then: 5 takes per sound → gates → review R04 (blind, 2 listeners, controls) → export ONNX FP16 and check size.
- **Outputs:** `runs/...`, `exports/uk-v1/`, `MODEL-CARD.md` (data, licence, sizes, known failures), `reviews/R04/`, `experiments/M4-learning-curve.md`.
- **Pass/fail:** definition of done rows 1, 3-10 and 14 for UK. **46 of 46 = go to M5.** 40-45 = fix the failing sounds (data or model) and re-review only those, up to 2 loops (guess). Under 40 = stop, write up which classes fail, and fix before M5. Plan B also needs its file under 30 MB (section 6.1) or a ruling from Kamal.
- **Effort:** 1-2 weeks (guess; replaced by the E0 throughput figure).
- **Needs Kamal:** about 30-45 min of the teacher's listening + a second listener.

### M5. US voice and accent switch

- **Goal:** one model, two accents (row 2).
- **Inputs:** M4 model; spk02 data.
- **Steps:** A4 fine-tune with the accent embedding (or a second Piper voice in Plan B); review with a US-trained listener + the teacher.
- **Outputs:** `exports/v1-ukus/`, `reviews/R05/`.
- **Pass/fail:** 46/46 US Correct; UK results unchanged (re-run the UK regression sample).
- **Effort:** 3-5 days (guess).
- **Needs Kamal:** a US-trained listener (about 45 min).

### M6. Blending

- **Goal:** segmented chain + blended word in one call (section 8.3).
- **Inputs:** Block B, Block C, aligned corpus word pairs, the M5 model.
- **Steps:** make sure `word` tokens and the duration predictor are trained on enough joined speech; build `eval/sets/blend20.json`; generate per voice; gates (letter names, length); listening.
- **Outputs:** `reviews/R06/`, `experiments/M6-blending.md`.
- **Pass/fail:** row 13 (18 of 20 per voice).
- **Effort:** 1 week (guess).
- **Needs Kamal:** confirm the blend-style ruling made before M1 sitting 2 still stands (segmented with pauses, or continuous for continuants). About 30 min of listening. The 10 new test words are listed in section 4.2.

### M7. On-device export and speed

- **Goal:** rows 14-16 proven on real hardware.
- **Inputs:** M5 or M6 exports.
- **Steps:** FP16 ONNX; a small test page using onnxruntime-web (WASM) that plays a sound and logs time to first audio; the same on Kamal's cheapest Android (Chrome, and ONNX Runtime Mobile if the app is native); measure total download size including the runtime; try int8 only if the FP16 files are over 30 MB, then re-run review R04's items.
- **Outputs:** `exports/v1-web/`, `experiments/M7-device.md` (device, browser, RTF, ms to first audio, MB).
- **Pass/fail:** under 30 MB model files; RTF (defined in 6.1) under 0.3; ONNX matches PyTorch: mean abs mel difference under 1e-3 on the 46 sounds (guess) and every ONNX take still passes gates 1-11.
- **Effort:** 3-5 days (guess).
- **Needs Kamal:** pick and lend the low-end Android device (he owns this; no device is chosen yet).

### M8. Voice conversion for extra voices (side route, only if E0 arm V passed)

- **Goal:** more voices from teacher clips with no model change.
- **Steps:** convert accepted spk01 takes into 2-4 target voices; gates; review.
- **Outputs:** `vc/<voice>/`, `reviews/R08/`.
- **Pass/fail:** 46/46 Correct per new voice; or drop VC. The bar differs from E0 (10 of 12) on purpose: E0 asks "is it worth more work?", M8 asks "can we ship it?".
- **Effort:** 2-3 days (guess). **Needs Kamal:** listening time; the VC model licences must be clear first.

### M9. Urdu (multilingual)

- **Goal:** Urdu letter sounds from the same model, with Urdu symbols.
- **Inputs:** PHOIBLE (inventory only), the MFA Urdu dictionary + VoxCommunis (CC0), Common Voice Urdu (CC0 per its dataset page; size and speaker count not researched, UNVERIFIED), the 36 existing Taleemabad Urdu clips (once checked), an Urdu teacher.
- **Steps:**
  1. Listen to the 36 Taleemabad Urdu clips: are they sounds or letter names? Who owns them?
  2. With an Urdu teacher, write the Urdu sound rules (the same questions as section 3: what "Correct" means for each class, lengths, the aspirated and retroflex stops, nasal vowels). Do not assume English rules carry over.
  3. Write `inventory/ur.tsv`; add symbols at ids 80+.
  4. Record OIS-UR with the same protocol (one Urdu teacher, 12 takes per sound + blends).
  5. Align Common Voice Urdu with MFA; add it as `mode=word` data; check URDUTTS and UrduSpeech licences before using them.
  6. Fine-tune the M5/M6 model with `lang=ur` (Plan A; for Plan B, a separate Urdu Piper voice); run E0-style gates and an Urdu teacher's blind review.
- **Outputs:** `inventory/ur.tsv`, `data/manifests/ur_*.jsonl`, `exports/v2-en-ur/`, `reviews/R09/`.
- **Pass/fail:** every Urdu sound Correct for 2 Urdu-trained listeners; English regression sample unchanged.
- **Effort:** 2-3 weeks, mostly people time (guess).
- **Needs Kamal:** find the Urdu teacher and a second Urdu listener; recording and review time; a ruling on the rights to the 36 Urdu clips.

### M10. Release v1

- **Goal:** ship the model in Sound Garden or Phonics Studio with release control.
- **Steps:** generate the final takes; hash them; regression sample (5 fresh takes per sound) reviewed; model card (`MODEL-CARD.md`: data and licences, sizes, known failures, gate version, review rounds); publish (if Kamal says go). Release mechanics: copy the approved, hashed takes into the chosen app repo's assets, list their `sha256sum` in `RELEASE.md`, tag the repo. No child playtest in this plan (section 8.4 row 18).
- **Outputs:** release tag, hashes, `MODEL-CARD.md`, `reviews/R10/`.
- **Pass/fail:** every row of section 8.4.
- **Needs Kamal:** the go to ship; which app (Sound Garden or Phonics Studio) gets the files; any child testing, only through his own separate consent step.

**Order and parallel work:** M0 → M1 → M2. M3 recording can start during M2. M4 → M5 → M6 → M7 in order. M8 can run any time after M2 (if V passed). M9 starts after M6. M10 last.

---

## 10. Risks and unknowns

| # | Risk or unknown | Status | What resolves it |
|---|---|---|---|
| 1 | Any model can say a clean single phoneme. We found no source that tests one-token input on a small TTS | UNVERIFIED | E0 (M2) |
| 2 | Piper's alignment (MAS) on one-token items | UNVERIFIED | E0 arm P |
| 3 | How much isolated data a model needs. The 30 min figure is for voice adaptation on sentences | unknown | M4 learning curve |
| 4 | The teacher can and will record, and a second trained listener exists | unknown | Kamal, M1 |
| 5 | The list of the 12 unapproved review-3 UK sounds was lost | lost | Kamal's memory, or re-review in M1 |
| 6 | The US set has never been reviewed | open | M5 |
| 7 | Class rules for y, ð, ʒ, schwa and diphthongs are our extensions, not rulings | guess | the teacher in M1 |
| 8 | Teacher's stop release vs reading science's "no schwa" | open; the teacher's human clips win | M1 review |
| 9 | LibriTTS-R licence conflict (one field says CC BY-NC-ND) | UNVERIFIED | M0 |
| 10 | MFA dictionary licences; whether a UK MFA dictionary exists | UNVERIFIED | M0 |
| 11 | GPL-3.0 effect on shipping Piper-trained weights (GPL-3.0 itself confirmed); Piper checkpoint licences; Piper file size over 30 MB (probable) | UNVERIFIED | M0 (Kamal), E0 |
| 12 | VC licences (kNN-VC, Seed-VC, RVC, FreeVC, OpenVoice) | UNVERIFIED | M0 |
| 13 | VC smears stops and fricatives on isolated sounds | untested | E0 arm V |
| 14 | Forced aligner accuracy on very short phones | not measured | M3 spot-check |
| 15 | Phone recogniser accuracy on our adult human clips (58% top-1 was child audio) | unknown | M0 step 7 |
| 16 | Spark throughput; aarch64 wheels for torch, MFA, onnxruntime, Piper | unknown | M0, E0 |
| 17 | Phone speed: no phone benchmark found; Vocos is slow in ONNX; HiFi-GAN class is about 26-28 B MACs per second of audio | source + unknown | M7; cached takes as fallback |
| 18 | The 36 Urdu clips: sounds or letter names, and who owns them | unknown | M9 step 1 |
| 19 | URDUTTS (89 h) and UrduSpeech (156 h) licences; CLE corpus terms | UNVERIFIED | M9 |
| 20 | AK2 speaker consent for training and calibration | not on record | M0 (Kamal) |
| 21 | Licences of the models that made the 34 approved synthetic UK clips; the files are not found | UNVERIFIED | M0; until then, not used |
| 22 | Kaggle not searched; an isolated-phoneme dataset might exist | gap | a 15-minute search in M0 step 4b |
| 23 | Share-alike (CC BY-SA) data in a trained model | legally unsettled | avoid in the core model |
| 24 | Shipped model output drifts from approved takes | design risk | ship hashed approved takes; regression sample each release |

---

## 11. Licence table

"Status" says how sure we are. Fill the M0 column during M0.

| Item | Licence | Status | Our use | M0 result |
|---|---|---|---|---|
| Our own recordings (OIS) | ours, via consent + rights assignment | to do | train, ship, maybe open release | |
| AK2 human clips | Kamal approved public use; training consent unknown | partial | train or calibrate only after cutting, teacher re-check and consent | |
| ReadingCraft | treated as copyrighted (Kamal; terms not read) | known | reviewer comparison listening only; never to recording speakers; never training | n/a |
| Jugnu clips | approved public as a "before" example | known | known-wrong controls | n/a |
| VCTK | CC BY 4.0 | third-party mirror only; official page does not name it; unconfirmed | pretrain, VC targets | |
| LibriTTS-R | CC BY 4.0 (OpenSLR, HF header) vs CC BY-NC-ND (HF BibTeX field): conflict confirmed by a critic's check | conflict | nothing downloaded until resolved in M0 | |
| Hi-Fi TTS | CC BY 4.0 | OpenSLR page | pretrain, vocoder | |
| Common Phone | CC0 + Common Voice terms | Zenodo | critic training | |
| Common Voice Urdu | CC0 | dataset page | Urdu pretrain | |
| VoxCommunis | CC0 | HF card | Urdu alignments | |
| MFA acoustic models | CC BY 4.0 | docs | alignment | |
| MFA dictionaries (US, UK, Urdu) | not found | UNVERIFIED | alignment | |
| PHOIBLE | CC BY-SA 3.0 (per Wikipedia) | UNVERIFIED on its own site | phone lists only | |
| Wikimedia Commons IPA clips | per file; some come from the UCLA archive | UNVERIFIED | sanity references, CC0/CC BY only, never a UCLA-origin clip | |
| Piper code (piper1-gpl) | GPL-3.0 | confirmed on the repo page | Plan B | |
| Piper checkpoints (en_GB alba medium) | collection tagged MIT; model card: data CC BY 4.0, Hi-Fi TTS base | model card read; chain to check | Plan B base | |
| HiFi-GAN code and checkpoints | not researched | UNVERIFIED | Plan A vocoder, E0 | |
| Vocos | MIT | [02] | not planned | n/a |
| FastSpeech2 implementation for E0 | pick one with MIT or Apache | to check | E0 arm D | |
| tiny-voca | Apache-2.0 | HF card | size reference only | n/a |
| Matcha-TTS | MIT (third-party pages) | UNVERIFIED | not planned | n/a |
| StyleTTS2, Kokoro | UNVERIFIED | UNVERIFIED | not planned | n/a |
| kNN-VC, Seed-VC | not found | UNVERIFIED | E0 arm V, M8 | |
| espeak-ng | believed GPL | UNVERIFIED | offline phonemising only, never shipped | |
| Whisper, wav2vec2 espeak models, ZIPA, POWSM | not researched | UNVERIFIED | evaluation only, never shipped | |
| onnxruntime / onnxruntime-web | not researched | UNVERIFIED | runtime | |
| URDUTTS, UrduSpeech | not seen | UNVERIFIED | Urdu, only after a check | |
| Seeing Speech, UCLA archive, IPA Handbook, Iowa, Jolly Phonics, Twinkl, Yoto, TIMIT, Buckeye, L2-ARCTIC, MyST | restrictive | known | **none** | n/a |

---

## 12. What we will NOT do

These methods have already failed or are ruled out [03 s1.5, 02 s6]:

1. Text-prompted TTS clones for isolated sounds (Chatterbox, Qwen3, F5, Kokoro clones of a stock voice). The teacher judged them "not correct".
2. Kokoro tricks: tripled letters (sss, lll, rrr, fff, www) turn into letter names; bare "eh/ih/ay" spellings give wrong vowels; lone "zh" fails.
3. Long held sounds of 1-1.5 s ("robotic", "like an engine").
4. "Stretched" clips, or anchor words used as sound clips.
5. "buh duh guh tuh" spellings (schwa tail, 0.6-1.0 s stops).
6. Video models (Veo/Flow, LTX) or default voices for isolated sounds ("ess" for s, "tee" for t).
7. Whisper, MFCC-DTW closeness or any machine score as the judge. They only reject or sort.
8. Training on ReadingCraft or any forbidden source in section 4.4.
9. Codec or LLM-style TTS (NeuTTS, Pocket TTS style) as the shipped model: too big, or untested on odd input.
10. Shipping "the model" for the 46 sounds of a recorded voice instead of hashed, approved takes (scope statement, section 1).
11. Starting with a model trained from scratch on only about 1 h of isolated clips. It would most likely memorise (guess [01 s3]); pretrain on joined speech first.
12. Recording children, or any child playtest, without a separate consent step owned by Kamal.

---

## 13. Second model: the listener (added 2026-12-11, Kamal's goal)

Kamal's goal is now two models that work as a pair:

| Model | Job | Status |
|---|---|---|
| **Speaker** (sections 6 to 9) | Given a sound id, say the sound correctly | Round 1 training |
| **Listener** | Hear a child (or anyone) say a sound and answer: which sound was it, and was it correct | Critic v1 exists as a seed (`critic/`), far too weak |

### 13.1 What the listener must do

Input: up to 2 s of audio from a phone or laptop microphone, plus the sound the child was asked to say.
Output: `correct`, `not sure`, or `try again`, with the sound it heard. It must run on the device
(browser or low-end Android), under 30 MB (guess), and nothing the child says leaves the device.

Rule carried over from Sound Garden: the listener may confirm a correct sound, but it must not
mark a child wrong unless it is very sure. "Not sure" is a valid answer. A child wrongly told
"wrong" is worse than a missed mistake.

### 13.2 What we already know (do not repeat these)

- Sound Garden spike: no existing model judges a child's single sound well. Best 58% top-1 of 43
  sounds on real child audio. Synthetic TTS sounds did not transfer to children (13%).
- Round 1 checker there reached 68.6% on test children on the server, but 57.2% on the real browser
  path. Always score on the shipped path.
- Critic v1 here: 23 to 41% top-1 on a held-out adult voice with 2 training voices.
- Whisper and the wav2vec2 phone recogniser are near-blind on bare sounds.

### 13.3 How the two models help each other

1. Every real clip and every voice-converted clip that trains the speaker also trains the listener.
   Voice conversion into child-like voices gives child-style training audio without recording children.
   This is untested: section 13.2 says synthetic audio did not transfer, so we measure it, we do not assume it.
2. The listener is the speaker's machine critic (the gauntlet judge). A better listener makes
   every training round of the speaker easier to score.
3. The speaker can generate hard examples for the listener (near-miss sounds such as f for th,
   "buh" for b, letter names) so it learns the common mistakes.

### 13.4 Data the listener needs

| Data | Have | Note |
|---|---|---|
| Correct adult sounds, many voices | 315 real clips + voice conversion | Growing |
| Common wrong versions (letter names, added "uh", near sounds) | 23 known-wrong clips, plus what the speaker can generate | Needs a list of real child mistakes from the teacher |
| Real children saying isolated sounds | None of our own. Open child corpora were not found with a usable licence | The real blocker |
| Test set of real children | None | Without it we cannot claim it works on children |

Children's recordings need a separate consent step owned by Kamal (parent consent, a withdrawal
path, storage on our machines only). Nothing in this plan records a child before that exists.

### 13.5 Milestones

- **L0** Retrain the critic on all adult data with speaker-held-out tests. Pass: 80% top-1 on a held-out adult voice (guess).
- **L1** Add voice-converted child-like voices and mistake examples. Test on open child speech where the licence allows evaluation (speechocean762 child speakers). Report accept-correct and accept-wrong rates.
- **L2** Small model that runs in the browser (distil from the big encoder, ONNX). Score on the shipped path.
- **L3** Real child test set (needs consent step): about 20 children, 47 sounds, 2 takes, two labellers (guess). This is the only gate that lets us say "works for children".
- **L4** Wire into Sound Garden as "confirm when heard"; marking a child wrong stays off until L3 passes 90% accept-correct at under 10% accept-wrong (the Sound Garden bar).

## Changelog: critic round 1

B = research/critic-r1-build.md, F = research/critic-r1-facts.md. Fixed 52 (2 with a partly rejected point), rejected 0 whole findings.

- B1 fixed: Plan B full command sequence from the raw guide (6.3); Plan A layer sizes, losses, optimiser, mel, vocoder, layout (6.2).
- B2 fixed: gate calibration moved to M1 after R01; M0 only builds gates v0.
- B3 fixed: AK2 described as research 03 does; cut and teacher re-check before use (4.1, M0 step 5).
- B4 fixed: one scope statement in section 1, used in 2, 8.2, 8.4 and 12.
- B5 fixed: E0 arm D starts from a pretrained checkpoint, or is not run.
- B6 fixed: E0 pass rule uses the teacher plus Kamal as a stated non-expert second listener.
- B7 fixed: 46 versus 44 explained on purpose in 8.4 row 1.
- B8 fixed: M4 go rule (46, 40-45, under 40), regression is 5 takes, A/B wording and review path made one.
- B9 fixed: session timing recomputed (about 8 s per take) in 4.2 and M1.
- B10 fixed: E0 item count recomputed as 160.
- B11 fixed: blend style ruled before M1 sitting 2.
- B12 fixed: blend list relabelled; 10 new M6 words named.
- B13 fixed: qu and x are recorded iso items with own symbols, and token pairs in word mode.
- B14 fixed: token names in JSON, ids in ONNX, mapped by symbols.tsv.
- B15 fixed: Plan B size stated (probably about 60 MB, unverified) and the ship condition.
- B16 fixed: phonemes.json, num_symbols, id layout, MAS fallback in 6.3 and E0 step 1.
- B17 fixed: install packages, venv, build, pinned commit in 6.3 step 1.
- B18 fixed: LUFS dropped for short clips; peak and active-part RMS (guesses); fades labelled guess.
- B19 fixed: browser constraints, AudioWorklet 24-bit WAV, arecord fallback, soxi check in M0.
- B20 fixed: ReadingCraft never played to speakers; reviewers only.
- B21 fixed: withdrawal path, separate open-release box, no child playtest, broken cross-reference removed.
- B22 fixed: Block C is about 150 sentences we write ourselves.
- B23 fixed: LibriTTS-R not downloaded until M0 resolves it (4.3, A1, M3).
- B24 fixed: checkpoint licence chain checked in M0; Plan B research-only if any link is NC.
- B25 fixed: wav2vec2 candidate named, flagged UNVERIFIED, checked in M0.
- B26 fixed: calibration method written in 8.1.
- B27 fixed: Common Voice Urdu figures marked UNVERIFIED; recording time marked guess.
- B28 fixed: RTF defined; ONNX parity metric given; no runtime budget by choice.
- B29 fixed: owners stated; every "find" or "ask" item is Kamal's.
- B30 fixed: section 10 reference, "existing recipe" and "existing plan" removed; date placeholder set.
- B31 fixed: ladder counts, `long` take excluded from Plan B and never shipped.
- B32 fixed: release mechanics and model card fields in M10; app choice is Kamal's.
- B33 fixed: base folder stated once in 4.1.
- F1 fixed: ReadingCraft copyright labelled as Kamal's instruction; no recording-side use.
- F2 fixed: "we found no open dataset", Kaggle gap, in README and section 1.
- F3 fixed: "nobody has tested" reworded to "we found no test".
- F4 fixed: two voices labelled our extension of research 02's one voice.
- F5 fixed: durations labelled "summary", teacher words quoted, gate bands wider.
- F6 fixed: "feather" is our pick, not a ruling.
- F7 fixed: size arithmetic redone (params x bytes); acoustic cap 5 M params at FP16.
- F8 fixed: "under 30 MB" stated as our judgement and arithmetic, untested.
- F9 fixed: HiFi-GAN 26-28 B MACs per second noted against the speed target.
- F10 fixed: same as B12.
- F11 fixed: same as B6; limit stated.
- F12 fixed: same as B7.
- F13 fixed: tiny-voca synthetic data and TinyTTS caveats added to 6.1.
- F14 fixed: Commons clips from UCLA or other forbidden origins excluded.
- F15 fixed (partly rejected): Common Phone and names-only comparison labelled; spark point rejected, plan already says "from memory notes".
- F16 fixed: calibration uses OIS only, AK2 after consent.
- F17 fixed: same as B31.
- F18 fixed: raw guide read in full; summary-only caveat removed.
- F19 fixed (partly rejected): section and Whisper wording fixed; MFA licence point rejected, the critic found no error.

# 01 - Where does the data come from?

Date: 2026-12-11. Goal: audio of the 44 English phonemes said in isolation, the way a phonics teacher says them (pure sound, never the letter name), to train or fine-tune a tiny phoneme-to-sound model. Later: blends and Urdu.

How to read this: every claim has a URL. Anything I could not check on the page is marked **UNVERIFIED**. Licence strings below come from search snippets and dataset cards, not from a lawyer. Check each licence page before you ship anything.

## Short answer

1. **There is no ready-made open dataset of isolated phonics sounds.** I searched Hugging Face, Zenodo and the wider web. Nothing fits (details in section 2).
2. Running-speech corpora give you many speakers, but a phone cut out of a word is not a teacher's sound (section 1).
3. The open isolated-sound sources are tiny or restricted: Wikimedia Commons IPA clips (one voice each, mixed licences), UCLA archive (non-commercial), Seeing Speech (bans AI training).
4. So the plan has to be: **record our own teacher set, make it bigger with careful augmentation, and use open running-speech corpora only as a pre-training and alignment base.**
5. The papers say 30 minutes of clean target audio is enough to fine-tune a pretrained TTS for a new voice. Our task is stranger (isolated sounds), so expect to need targeted data, not just a voice.

---

## 1. Corpora with phone alignments (cut phones from running speech)

| Corpus | Size / speakers / accent | Licence (commercial OK?) | Phone alignments | Link |
|---|---|---|---|---|
| TIMIT | 630 speakers, 8 US dialects, read sentences (size not checked) | LDC licence. LDC says non-members and not-for-profit members cannot use LDC data to develop commercial products; for-profit membership needed. **No** unless you join | Hand-checked phone labels (from my background knowledge, UNVERIFIED on the page I read) | https://catalog.ldc.upenn.edu/LDC93S1 and https://www.ldc.upenn.edu/node/13047 |
| Buckeye | 40 speakers, Ohio US, free conversation | Free for **non-commercial** only. Licence bans derivative works and each lab needs its own licence. **No** | Hand-corrected phone labels (UNVERIFIED on page) | https://buckeyecorpus.osu.edu/License.pdf and https://buckeyecorpus.osu.edu/php/faq.php |
| LibriTTS-R | about 585 h, 2,456 speakers, US-leaning audiobooks (UK mix exists but not checked) | CC BY 4.0 on OpenSLR and the HF card. One BibTeX field on HF says CC BY-NC-ND, so check. Probably **yes** | No phones shipped. Run Montreal Forced Aligner (MFA) yourself | https://openslr.org/141/ and https://huggingface.co/datasets/mythicinfinity/libritts_r/blame/main/README.md |
| MFA English (US) ARPA model | Aligner, not a corpus | Model files CC BY 4.0 (MFA default); the dictionary's own licence not found, UNVERIFIED | This is the tool that makes the alignments | https://mfa-models.readthedocs.io/en/latest/dictionary/English/English%20%28US%29%20ARPA%20dictionary%20v3_0_0.html |
| VCTK | about 44 h, 109-110 speakers, many UK/Scottish/other accents, mixed gender | CC BY 4.0 per v0.92 release notes. **Yes** | None shipped. Use MFA | https://huggingface.co/spaces/GipAdonimus/Real-Time-Voice-Cloning/raw/main/samples/VCTK.txt (release notes) |
| Hi-Fi TTS | about 291.6 h, 10 speakers, 44.1 kHz, US | CC BY 4.0. **Yes** | None. Use MFA | https://www.openslr.org/109/ and https://arxiv.org/pdf/2104.01497 |
| LJSpeech | about 24 h, 1 US female | I believe public domain, but I did **not** verify it this session. UNVERIFIED | None. Use MFA | https://keithito.com/LJ-Speech-Dataset/ (not fetched) |
| Common Phone | 116.5 h, 11,246 speakers, 6 languages (English, French, German, Italian, Spanish, Russian per paper; I did not read the list) | CC0 (plus Common Voice legal terms: do not identify speakers). **Yes** | Yes: IPA TextGrids for every file, 101 symbols (auto-generated) | https://zenodo.org/record/5846136 and https://arxiv.org/pdf/2201.05912 |
| L2-ARCTIC | non-native English, 24 speakers (count from memory, UNVERIFIED) | CC BY-NC 4.0 per a 2026 benchmarking paper. Not checked on the official page. **No (likely)** | Hand-corrected phone labels for a subset (UNVERIFIED) | https://arxiv.org/pdf/2601.14046 |
| CMU ARCTIC | about 1,100 sentences per speaker, a few US/other speakers | Free-use licence, not checked this session. UNVERIFIED | Labels shipped (UNVERIFIED) | http://festvox.org/cmu_arctic/ (not fetched) |
| speechocean762 | 5,000 utterances, 250 non-native (Mandarin) speakers, half children | Says free for commercial and non-commercial; OpenSLR lists CC BY 4.0, HF card lists Apache-2.0. Conflict, check | Phone-level quality **scores** (not time alignments) | https://www.openslr.org/101 and https://huggingface.co/datasets/mispeech/speechocean762/blob/main/README.md |
| MyST (children) | about 400-500 h, grades 3-5, science tutoring | Non-commercial CC BY-NC-SA 4.0 per LREC paper; paper says commercial licence also available | No | https://aclanthology.org/2024.lrec-main.1052/ and https://catalog.ldc.upenn.edu/LDC2021S05 |

Not checked: CSLU Kids, PF-STAR (not searched, budget). Both are almost certainly licensed for research only; treat as UNVERIFIED.

### Why a phone cut from running speech is NOT a teacher's sound

- **Coarticulation.** In a word, the phone is bent by its neighbours. The /a/ in "cat" is not the /a/ a teacher holds on its own. A cut phone keeps the shape of its neighbours.
- **Stops have no real release.** /p/ /t/ /k/ /b/ /d/ /g/ are a closure (silence) plus a burst. In running speech the burst often merges into the next sound or is dropped. A teacher says a short "p(h)" or "tuh" with a clear burst and almost no vowel. A cut stop is mostly silence or a vowel's start.
- **Duration is wrong.** Phones in speech last 50-100 ms. A teacher holds "sss" or "mmm" for 0.5-1 s and says vowels long and clear. Stretching a cut phone with a tool makes it sound fake.
- **Boundaries are blurry.** Aligner errors of 10-20 ms (typical, from my background knowledge, UNVERIFIED) are big for a 60 ms stop.
- **Stress and reduction.** Vowels in running speech are often reduced to schwa. Phonics needs the full vowel.
- **No "pure sound" culture.** Nobody in these corpora is trying to teach. The sound is the means, not the goal.

What they ARE good for: (a) pre-training a phoneme-to-audio model so it knows what each phoneme sounds like in context, (b) training or checking a phone aligner or a phone recogniser we can use as a **critic** for generated sounds, (c) many voices and accents, (d) blends: a cut phone pair from a real word is closer to a blend target than an isolated sound.

---

## 2. Sources of truly isolated phoneme audio

| Source | What it has | Licence | Commercial / AI training | Link |
|---|---|---|---|---|
| Wikimedia Commons IPA clips (e.g. "Voiceless alveolar fricative.ogg") | One clip per IPA symbol, a few seconds. Speaker mix varies (Peter Isotalo, User:Denelson83, UCLA archive clips, others) | **Per file.** Mixed. Some are CC BY-SA, some CC0. I could not open one page to read the licence box | Check every file. Attribution and share-alike may bind a trained model | https://commons.wikimedia.org/wiki/General_phonetics and https://internationalphoneticalphabet.org/ipa-sounds-folder/ipa-chart-with-sounds.html (the second says the clips are "free and/or copyleft" per file) |
| Lingua Libre | 1.4 million recordings, 315+ languages, mostly **words**, not phones. Includes Urdu words | CC BY-SA 4.0 per English Wikipedia (secondary source, not checked on site) | Probably yes with attribution; share-alike risk on a model is untested | https://meta.wikimedia.org/wiki/Lingua_Libre |
| UCLA Phonetics Lab Archive (Ladefoged and others) | Word lists and some sound charts in 100+ languages incl. Urdu page | Creative Commons, **non-commercial**, attribution | **No** | https://archive.phonetics.ucla.edu/archive_instructions.htm and https://archive.phonetics.ucla.edu/Language/URD/urd.html |
| UCLA Ladefoged teaching site | IPA charts with audio | Images CC BY-SA 3.0, but the site says the **audio belongs to many people** and permission cannot be given | **No** | https://phonetics.ucla.edu/ |
| Seeing Speech (Glasgow) | Clickable IPA charts with audio, MRI, ultrasound, animation | Main site: **no AI training, no machine learning, no automated transformation without written consent**. STAR sub-site CC BY-NC-ND 4.0 | **No.** Ask in writing if you want it | https://www.seeingspeech.ac.uk/ and https://seeingspeech.ac.uk/speechstar/ipa-charts |
| University of Iowa Sounds of Speech | Animated library of English phonemes with audio and video | Website retired; now a paid app. No licence terms found, UNVERIFIED | Assume **no** | https://now.uiowa.edu/node/31361 |
| IPA Handbook audio | Audio for the IPA Handbook illustrations | Licensed **to the IPA by its authors**, so not open | **No** | https://uvic.ca/humanities/linguistics/resources/ipa/audio/index.php |
| Ohio State IPA English charts (audio by Philip Neal Whitman) | One speaker, English consonant and vowel charts with audio | CC BY-NC per the snippet, UNVERIFIED | **No** | https://ielp.ehe.osu.edu/files/2025/09/IPA_English.pdf |
| Hillenbrand 1995 vowel data | 12 American English vowels in /hVd/ words, many speakers (men, women, children; speaker count not confirmed in my search), with steady-state timing file | Licence not found, UNVERIFIED. Posted "with Jim Hillenbrand's permission" | Unknown; write to the author | https://github.com/santiagobarreda/hillenbrand_et_al_1995 |
| Letters and Sounds (UK DfE) | Teaching **PDFs**, Crown copyright; a repository copy is under Open Government Licence. No official audio found | Text only | n/a for audio | https://www.gov.uk/government/publications/letters-and-sounds and https://dera.ioe.ac.uk/11858 |
| Jolly Phonics, Twinkl, Yoto phonics audio | Commercial audio sets | All rights reserved; I did not find licence terms. Copying them as training data is **not safe** | **No** | https://uk.yotoplay.com/products/phonics-letters-and-sounds-phase-2 (example of a paid product) |
| CSLU ISOLET | 150 speakers say each **letter name** twice (the thing we do NOT want) | LDC | No | https://catalog.ldc.upenn.edu/LDC2008S07 |

### Hugging Face / Zenodo / Kaggle searches (what I actually found)

- HF search "phonics" gave only text tables: `tysonchernen/lira-phonics` (36,002 pronunciations, 184 phonics rules, CC BY 4.0, **no audio**) and a few empty or unrelated sets. https://huggingface.co/api/datasets?search=phonics
  - The `lira-phonics` rules table is useful for **grapheme-to-sound labels**, not audio. Link: https://huggingface.co/datasets/tysonchernen/lira-phonics (id from the search; I did not open the card).
- HF "isolated phoneme" search returned an empty list from the API.
- Closest HF hits are not isolated: `pklumpp/CommonPhoneDataset` (sentence level) https://huggingface.co/datasets/pklumpp/CommonPhoneDataset, `sakshee05/alphanumeric-audio-dataset` (about 210 files, contents **unconfirmed**, possibly letter names) https://huggingface.co/datasets/sakshee05/alphanumeric-audio-dataset/tree/main, `gilkeyio/CV13-USA-Phoneme` (Common Voice with phones, contents unconfirmed).
- Zenodo: no isolated-phoneme set. Closest is "Listen Like Humans" (10,731 single words, 7 talkers, 6 of them Apple "Say" synthetic voices) https://zenodo.org/records/20564345. It is words, not phones.
- I did **not** search Kaggle (budget). Treat as UNVERIFIED gap.
- Verdict: **no open dataset of isolated phonics sounds exists that I could find.** A real gap, and it is the reason for section 3.

---

## 3. Recording our own

### What the papers say about data size

| Paper | Finding | Link |
|---|---|---|
| Chen et al. 2021, FastPitch adaptation | 30 min of transcribed audio from a new speaker gives quality comparable to training from scratch on more than 27 h. They tested 1 min to 1 h | https://arxiv.org/pdf/2110.05798 |
| Noise-augmented ForwardTacotron 2025 | 5 min of target data plus 4 high-resource speakers works; 20 min closes the gap to a strong baseline | https://arxiv.org/html/2501.05976v1 |
| Voice Filter 2022 | Few-shot adaptation from about 1 min using voice conversion on top of a good TTS | https://arxiv.org/pdf/2202.08164 |
| AdapterMix 2023 | Adapter modules trained on reference clips of 1 min or less | https://arxiv.org/pdf/2305.18028 |
| SPEAR-TTS 2023 | Works with 15 min of parallel data from one speaker (needs big untranscribed pre-training) | https://arxiv.org/pdf/2302.03540 |

I read search summaries only, not the full papers. Verify numbers before you cite them.

**Important caveat.** All these papers adapt a **voice** on normal sentences. Our job is different: we need a model to produce a sound type that is outside its training distribution (isolated phones). A voice-adaptation number is a lower bound for the voice part only. No paper I found measures how much data it takes to teach a TTS isolated phones. That is an open question; plan to measure it.

### My recommendation (opinion, not from a paper)

Recording protocol, minimal but good:

| Item | Suggestion |
|---|---|
| Speakers | At least **3** (target: 2 female + 1 male; 1 UK accent + 1 US accent if you can find them). One speaker is good enough for a first proof of concept only |
| Phoneme list | 44 phonemes (24 consonants incl. sh ch th-voiced th-unvoiced ng zh; 20 vowels/diphthongs incl. r-vowels as your scheme defines) |
| Takes | **10-15 takes per phoneme per speaker**, from a card showing the target sound, not the letter |
| Variation per phoneme | Short (about 0.3 s), normal, long held (about 1 s, continuants only); one falling and one rising pitch; one **in a ladder** ("sss, sss, sss"); one soft and one clear. Stops: only short, never held |
| Blend material | For c-a-t style blends, also record 30-50 CV and CVC chains said the teaching way ("k...a...t, cat") |
| Mic / room | Large-diaphragm condenser or a decent USB mic, pop filter, 15 cm away, off-axis to avoid p-pops. A treated or very quiet room. Noise floor below -60 dBFS. No reverb |
| Format | 48 kHz, 24-bit WAV, mono, no processing. Keep levels peaking around -6 dBFS |
| Labels | File name `spkr_phoneme-ARPAbet_IPA_take_variant.wav`. A CSV with phoneme, IPA, ARPAbet, speaker, accent, intended duration class, pitch class, notes, **a reviewer flag** (a second person says accept or reject) |
| Review | A phonics teacher listens to every clip. Reject clips with extra vowels ("suh" for /s/), letter names, mouth clicks |

Rough amounts (my estimate):

- 44 phonemes x 12 takes x about 1.5 s = about 13 min of sounds per speaker. Plus blend chains and silences, about 20-25 min raw recording per speaker. **That is about the 30-min figure** the voice-adaptation papers use.
- (a) **Fine-tuning a small pretrained TTS** on isolated sounds: 20-40 min per speaker of curated clips is a plausible start; 1-3 speakers. The unknown is whether the base model can unlearn "add a vowel", so expect to **freeze most layers or use adapters** and to mix in some running speech so it does not forget how to speak.
- (b) **Training from scratch** a tiny phoneme-to-sound model: the output is a short clip per phoneme, a much easier problem than sentence TTS. A few hours of **mixed** data is realistic: pretrain on cut phones from LibriTTS-R/VCTK with MFA (hundreds of hours available), then fine-tune on the teacher set. A from-scratch model on only 1 h of isolated sounds will probably overfit and memorise. **UNVERIFIED guess; run a pilot first.**

You already have about 50 teacher letter-sound recordings from one staff member. Use them as the **pilot set and as the style reference** for the protocol above.

---

## 4. Augmentation and synthetic routes

| Technique | What it does | Evidence | Risk |
|---|---|---|---|
| Voice conversion (kNN-VC etc.) of the teacher clips to many voices | Turns one teacher into many | Amazon paper uses VC to augment low-resource expressive TTS: https://arxiv.org/pdf/2011.05707 . kNN-VC / kNN-TTS: https://arxiv.org/html/2408.10771v3 . A 2025 Idiap paper says kNN-VC needs at least 30 s of speech for phoneme coverage: https://publications.idiap.ch/attachments/papers/2025/Hermann_BLIZZARDCHALLENGEWORKSHOP_2025.pdf | VC models are trained on running speech, so they may **repair or "normalise" our odd isolated sounds** (stops, held fricatives), add a vowel or smear. Check each output with a phone recogniser and a teacher. Licence of the VC model and its training data matters (I could not verify Seed-VC's licence) |
| Pitch shift and tempo change | Cheap extra pitch and duration variety | A 2025 accented-TTS paper found simple pitch shifting helps when time is short: https://arxiv.org/pdf/2508.07426 | Large shifts change formants and make a child or robot voice. Keep within about +/-2 semitones (my guess) |
| Noise and room augmentation | Robustness | Noise-augmented training above (ForwardTacotron) | Keep the **clean** target for the output side; only augment the input in recogniser training |
| Approved synthetic clips (the few good ElevenLabs/Kokoro etc. outputs) | A bit more variety | None found specific to this | Small set; may carry the model's own errors; label as synthetic, down-weight, never evaluate on them |
| Cut phones from LibriTTS-R/VCTK (via MFA) | Many voices, many contexts | Section 1 | Wrong duration and no stop burst; use only for **pre-training**, with a flag telling the model it is a "context cut" |
| Overlapping and repeated "ladder" recordings | More takes from the same session | n/a | Adds nothing if all takes are near-identical; vary on purpose |

General rules: keep a clean **held-out test set of real teacher clips** that no augmentation touches; track which clip came from what; never mix evaluation with augmented data.

---

## 5. Later languages: Urdu and a universal phone set

| Source | What | Licence | Link |
|---|---|---|---|
| PHOIBLE 2.0 | Phoneme inventories: 3,020 inventories, 3,183 segment types, 2,186 languages. Gives the phones each language uses, not audio | CC BY-SA 3.0 per Wikipedia (not confirmed on phoible.org) | https://phoible.org/ and https://github.com/phoible/dev |
| Common Voice Urdu | Scripted speech v24: about 302 h recorded, 81.5 h validated, 498 speakers. v25: 294.6 h, 79.7 h validated, 501 speakers | CC0 | https://datacollective.mozillafoundation.org/datasets/cmj8u3pz600t9nxxbz9l2ck2n |
| MFA Urdu CV dictionary | Urdu lexicon (Epitran phone set) from VoxCommunis, for use with MFA alignment | Not checked; VoxCommunis is CC0 | https://mfa-models.readthedocs.io/en/latest/dictionary/Urdu/Urdu%20CV%20dictionary%20v2_0_0.html |
| VoxCommunis | Common Voice plus pronunciation lexicons plus word- and phone-level MFA alignments, in IPA-style phone sets; many languages. Whether Urdu is inside the main release not confirmed | CC0; cite Ahn and Chodroff 2022 | https://huggingface.co/datasets/pacscilab/VoxCommunis and https://aclanthology.org/2022.lrec-1.566 |
| Common Phone | IPA phones, but only 6 languages, **I did not confirm Urdu is one of them** (likely not) | CC0 | https://zenodo.org/record/5846136 |
| URDUTTS (LREC 2026) | 89 h studio-quality Urdu TTS speech with phonemized script | **Licence not seen**, UNVERIFIED | https://aclanthology.org/2026.lrec-1.859/ (check which of the two LREC 2026 Urdu results is the TTS set) |
| UrduSpeech (ASLP-lab) | 156 h Urdu with paralinguistic metadata | **Licence not seen**, UNVERIFIED | https://huggingface.co/datasets/ASLP-lab/UrduSpeech |
| CLE Pakistan corpus | 45 h, 82 speakers, "open content licence" | Old page, verify | https://www.cle.org.pk/Publication/papers/2010/usc6.pdf |
| UCLA archive Urdu page | Word list recordings | Non-commercial | https://archive.phonetics.ucla.edu/Language/URD/urd.html |
| CMU Wilderness | Not searched. UNVERIFIED | | |

For Urdu, the same story holds: **running speech with alignments is plentiful and open (Common Voice, VoxCommunis); isolated Urdu letter-sounds are not available and must be recorded** by an Urdu-speaking teacher using the same protocol. Urdu needs sounds English lacks (aspirated stops, retroflexes, nasalised vowels). PHOIBLE tells you the full list to record.

---

## 6. What to actually use (ranked)

| # | Source | Why | Licence risk |
|---|---|---|---|
| 1 | **Our own teacher recordings** (the existing 50 plus the protocol in section 3, 2-3 speakers, UK and US, female first) | The only data that matches the target. Everything else is supporting | None; get a written consent and rights assignment from each speaker |
| 2 | **LibriTTS-R + VCTK + Hi-Fi TTS**, aligned with MFA (CC BY 4.0 models) | Many voices, UK/US accents, commercial-friendly licences; pre-training and cut phones for blends | Low (CC BY 4.0, keep attribution). Check the one conflicting LibriTTS-R BibTeX note |
| 3 | **Common Phone** (CC0) | Ready-made IPA alignments (auto) across 11k speakers; good for a phone recogniser used as a critic | Low (CC0 plus Common Voice terms) |
| 4 | **Common Voice Urdu + VoxCommunis / MFA Urdu dictionary** (CC0) for the Urdu phase; **PHOIBLE** for the phone list | Only open route to Urdu phones | Low for CC0. PHOIBLE is CC BY-SA (share-alike on a derived table, not on a model, though untested) |
| 5 | **Wikimedia Commons IPA clips**, file by file, only those with CC0 or CC BY licence | A small clean reference set to sanity-check our own sounds (not for volume) | Medium: mixed per-file licences, one voice each; log every file's licence |

Do **not** use: Seeing Speech (bans AI training), UCLA archive and IPA Handbook, Iowa app, Jolly Phonics / Twinkl / Yoto audio, TIMIT/Buckeye/L2-ARCTIC/MyST for a commercial model (licence blocks it), unless you buy a licence.

---

## 7. Honest gaps

1. No open isolated-phoneme dataset exists that I could find. Kaggle, Hugging Face (only two keyword searches) and Zenodo were searched shallowly; a miss is possible.
2. No paper I found measures how much data a TTS needs to learn isolated phones. The 30-minute figure is for voice adaptation on normal speech. Our real data need is **unknown until a pilot is run**.
3. Wikimedia Commons per-file licences and speaker identity were not read (the tool never returned a Commons file page with a licence box). Must be checked by hand.
4. Licences marked UNVERIFIED: LJSpeech, CMU ARCTIC, L2-ARCTIC (official page), Hillenbrand, URDUTTS, UrduSpeech, MFA dictionary, Seed-VC, VC model licences, PHOIBLE on its own site.
5. Not covered: CSLU Kids, PF-STAR, CMU Wilderness, Kaggle, Iowa licence, Buckeye/TIMIT label quality claims.
6. Forced-aligner accuracy on very short phones and children's speech is not measured here.
7. Voice-conversion on isolated sounds is untested; it may erase exactly the features we want.
8. UK female data: VCTK has UK speakers but I did not count how many are female or how many are southern English. Verify before promising a UK voice.
9. Legal: the licence of a model trained on CC BY-SA audio (Lingua Libre, some Commons files) is not settled; avoid it for the core model.
10. Child-voice and child-safeguarding rules for any child recordings are out of scope here.

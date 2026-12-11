# 03 - How we know a phoneme model is right: local evidence, gates, review, definition of done

Written 2026-12-11. Plain English. Claims I could not check are marked UNVERIFIED. No teacher names or personal details are included.

---------------------------------------------------------------------------
## HALF 1 - LOCAL EVIDENCE
---------------------------------------------------------------------------

### 1.1 What the teacher has ruled (in order of date)

Sources: `~/.claude/projects/-home-oye-Documents-free-work-personal-agent-v2/memory/feedback_sg_teacher_review.md` and `project_sound_garden.md`.

| Date | Ruling |
|---|---|
| 12-08 review 1 | She listened to all 43 live sounds. 19 sounds had no correct clip. Only s, sh, f passed fully. Failures: letter names glued in front ("I, I, I... apple", "D.H. this"), stutters, pure vowels said as letter names. Rule: the clip is the sound, never the letter name, no lead-in. qu = kw. ey = long a. |
| 12-09 review 2 (side by side with ReadingCraft) | ReadingCraft right on every part-1 sound. Ours were "good but very short". Target = ReadingCraft style and length. |
| 12-09 | Accent: she chose BRITISH, woman's voice. Kamal then asked for BOTH: UK set (Kokoro bf_*) and US set (af_*), kept separate. UK o = /ɒ/. |
| 12-10 review 3 (British set) | 34 of 46 approved. Winning recipe: Chatterbox cloning a Kokoro bf_emma reference using Kamal's character spellings (vowels, r-vowels, held sounds), plus Fish S2-Pro, IndexTTS2 and CosyVoice3 for stops. |

### 1.2 Acceptance spec per class (what "correct" means to this teacher)

| Class | Sounds | Spec (from her rulings) |
|---|---|---|
| Stops | p b t d k g (also j, ch, w, qu, x treated alike) | About **0.4-0.5 s**. Short breathy vowel release, not a long "uh". Review-2 examples: p "pha", d "dha", g "gha", b "bhah", k "khu", j "jjah", w "wah", qu "khwa", x "khs". Review-3 tightening: p "pha"; t a short "tu", NOT "two"; j a short "ja"; ch "chu" with NO audible h; x = "ks" with no "uu". |
| Continuants | m n f s sh th l r ng vowels | About **0.65-0.8 s**. NOT 1-1.5 s (long holds sounded robotic, "like an engine"). This overrides the older "hold 1-1.5 s" rule. |
| Voiced fricatives | v, z | **Pure buzz, no vowel after it** (review 3). |
| h | h | **Breath only**. |
| l | l | "al" or "ul" (review 3). |
| Everything | all 44 | Never the letter name. No lead-in. Not a word. One clip = one sound. |

Reference lengths we measured (ReadingCraft clips, ffprobe): p 0.37 s, h 0.47 s, a-short 0.50 s, z 0.65 s, m 0.71 s, v 0.73 s, s 0.78 s. 47 clips, mean 0.57 s, max 0.84 s, total 26.8 s, all 44.1 kHz. Jugnu baseline note: Jugnu stops run 0.6-1.0 s vs ReadingCraft 0.26-0.45 s, and add the forbidden schwa tail (`sound-garden-refs/jugnu-baseline/FINDINGS.md`).

CONFLICT TO NOTE: the teacher wants a short breathy vowel after stops. Reading-science sources (section 3) say avoid a schwa on stops. They agree only if the "vowel" is a short breath release, not a full "uh". The human clips and ReadingCraft are the real definition; the numbers above are a summary of them.

### 1.3 Which sounds are still unsolved

- Review 3: 34 of 46 approved, so **12 not approved**. The per-sound list (`course/teacher/review3_uk.txt` in the session scratchpad) is no longer on disk. I could not find it. Which 12 = UNVERIFIED. Kamal's review-3 fixes name the likely problem sounds: v, z (vowel after buzz), stops p t j ch (too long / "two" / extra h), x ("uu"), l, h.
- Kokoro cannot say a lone "zh" (memory). Kokoro turns tripled letters (sss, lll, rrr, fff, www) into letter names; eh/ih/ay become wrong vowels (KAMAL_RESEARCH.md).
- US set (af_*) has had no teacher review yet in the notes I read. UNVERIFIED.
- Coverage audit: "ure" is truly untaught in the course.

### 1.4 Assets we already own

| Asset | Where | Count / facts | Use |
|---|---|---|---|
| Human teacher letter clips ("AK2", staff recording) | `sound-garden-refs/human-ak2/` | 56 files: **24 letter clips** A B C D E F G H I K L M N O P Q R S T U V W X Y (no J, no Z), about 30 word clips, a paragraph, one screener PDF. All 44.1 kHz mp3. Letter clips are 1.2-3.8 s long because the teacher says the sound usually twice (A 1.28, B 1.93, C 2.43, D 3.84, E 1.31, F 2.85, G 3.06, H 3.06, I 2.80, K 1.20, L 2.27, M 3.11, N 3.16, O 2.40, P 2.48, Q 2.04, R 3.16, S 2.56, T 2.51, U 2.61, V 2.40, W 2.19, X 2.17, Y 3.19 s). Letters only: they cover alphabet sounds, not digraphs/vowel teams. | Best natural reference we may use. Approved PUBLIC by Kamal 2026-12-10. Splitting into single utterances failed on F, P, M, U in one earlier attempt. |
| Split human clips | `phonics-studio-local/rc/human-*.mp3` | about 25 split sounds (cons f h l m n r s v w y; stops b ck d g p t; short a e i o u; extra qu x) plus word clips | ready references |
| ReadingCraft clips | `sound-garden-refs/readingcraft-local/` | **47 clips**, 26.8 s total, 44.1 kHz, one per sound incl. air ar ch er ear ng oi or ow qu schwa sh th th_v ure zh | The teacher's chosen target. **Copyrighted, internal only. Do NOT train on it or ship it.** Use only as a private listening reference. |
| Jugnu clips | `jugnu-baseline/clips/` | 23 TTS letter sounds (no K V Z) | Known NOT correct. Approved public as a "before" example only. |
| Night-run takes | `phonics-studio-local/voices/uk`, `voices/us` | 46 phonemes x 2 best takes per model, UK and US woman voice, ranked by MFCC-DTW. Manifest says "NOT a verdict" | Candidate/negative training and test material |
| Teacher-approved synthetic | UK set, 34 of 46 | Chatterbox clone of Kokoro bf_emma plus Fish S2-Pro / IndexTTS2 / CosyVoice3 for stops. Files not located by me. | Possible bootstrap data; licence of each model UNVERIFIED |
| Kamal's spelling research | `tts-spellings/KAMAL_RESEARCH.md` | spelling + IPA + Kokoro G2P check for 44 sounds | Input mapping, and a list of known letter-name traps |
| Phonics Studio | `phonics-studio-local/` | Built web app "Phonics Studio - 44 English Phonemes & Audio Lab": all 44 phonemes, word blending, listening games, teacher SSML/MP3 export for kids 4-8; and the "Voice Check" page where the teacher marks sounds, with buttons for ReadingCraft / Human teacher / Jugnu. Local only at localhost:8791. | the review tool already exists |
| Listening spike | `sound-garden/plan/falou-gauntlet/spike-listening/REPORT.md` | results below | evidence for section 2 |

### 1.5 Methods already proven dead (do not retry)

| Method | Result | Source |
|---|---|---|
| Text-prompted TTS clones of the River voice (Chatterbox, Qwen3, F5, Kokoro) | judged "not correct" | teacher review 12-08 |
| Kokoro with tripled letters (sss lll rrr fff hhh nnn www vvv zzz) | says the letter names (only mmm works) | KAMAL_RESEARCH.md |
| Kokoro with bare "eh/ih/ay/aah" spellings | wrong vowels; use the phoneme override `[x](/ipa/)` | KAMAL_RESEARCH.md |
| Kokoro lone "zh" | cannot say it | memory |
| Long held sounds (1-1.5 s) | robotic / engine | review 2 |
| "Stretched" clips and anchor words as sound clips | confuse teachers; dropped | review 1 |
| Jugnu "buh duh guh tuh" spellings | schwa tail, 0.6-1.0 s | jugnu-baseline |
| Whisper as a judge of pure sounds | cannot hear hisses; use only to catch letter names / wrong words | phonics-video SKILL.md |
| Veo/Flow, LTX, Chatterbox default voice for isolated sounds | Veo said "ess" for s; LTX "tee" for t; Chatterbox "IS, SIS-IS" | phonics-video SKILL.md |
| Machine judges of a single child sound | best 58% top-1 of 43 on child phone audio; Kokoro-synthetic training transfer 13%; Whistle LoRA fine-tune 27%; teacher-model 68.6% fell to 57.2% on the shipped browser path | project_sound_garden.md |
| Perchance image/voice generators | blocked by Cloudflare (images only, noted for completeness) | memory |
| MFCC-DTW closeness score as a verdict | Kamal/we call it "a hint for sorting"; it is not a judge | jugnu-baseline, manifest |

---------------------------------------------------------------------------
## HALF 2 - HOW DO WE KNOW THE MODEL IS RIGHT
---------------------------------------------------------------------------

Web budget used: about 9 searches. The search tool returned snippets; I did not open full papers. Where a number is not in a source I say so.

### 2.1 Automatic gates for one isolated clip

Bottom line: **no published tool is shown to judge an isolated phone well.** All the public results I found are on words or sentences. Use machines only as cheap rejectors (they catch gross failure), never as the approver.

| Gate | What it can do | Published accuracy on ISOLATED phones | Limits |
|---|---|---|---|
| wav2vec2 phoneme CTC (facebook/wav2vec2-lv-60-espeak-cv-ft, wav2vec2-xlsr-53-espeak-cv-ft; paper arXiv 2109.11680, UNVERIFIED id from memory) | outputs espeak IPA string for a clip. Good "does the clip contain the right IPA symbol?" first filter | None found. Benchmarks are on connected speech (PER). | Trained on running speech with context. A 0.4 s clip has no context; CTC blank/insertion errors. Our own spike: no model above 58% top-1 on 43 sounds. |
| ZIPA (arXiv 2505.23170) | Zipformer phone recogniser, 64M params beat older 300M models per its authors | None for isolated | same; connected-speech PER only |
| POWSM (arXiv 2510.24992) | open Whisper-style phone recogniser; authors say it matches/beats wav2vec2-phoneme and ZIPA at similar size | None for isolated | same. A 2026 comparison (arXiv 2603.29042) tabulates MultiIPA, wav2vec2-phoneme, POWSM, ZIPA on accented English / multilingual sets, but I could not read which column is which. UNVERIFIED numbers. |
| Allosaurus (arXiv 2002.11800) | universal phone recogniser, any language | None. Reported 64-84% PER on hard low-resource languages in one study | Old, high error; only a weak sanity check |
| Whisper | Useful ONLY as a **letter-name / real-word detector** (it caught "I, I, I", "D.H." in review 1) | not applicable | Hallucinates on short/non-speech audio (arXiv 2501.11378, 2402.08021); cannot hear hisses/buzz; a clean "s" may transcribe as nothing or "Yes". Treat "nothing heard" as inconclusive, "heard a letter name" as a fail. |
| Goodness of Pronunciation (GOP) | posterior of the target phone vs competitors after forced alignment | none for isolated | Needs forced alignment; boundary errors cause false positives (arXiv 2507.16838, 2310.13974). Alignment of a lone 0.4 s phone is nearly degenerate. Possible use: **GOP-like score = log posterior of target IPA from the CTC model over the whole clip**, compared against the same score on the human reference clip for that sound. UNVERIFIED that it separates good/bad. |
| Distance to human reference (DTW on MFCC / WavLM / HuBERT embeddings) | relative "how close to the reference" | none published for phoneme correctness | Already used by us (60% MFCC-DTW + 25% length + 15% loudness shape); mean closeness of approved takes was 40 vs Jugnu 30: weak separation. Speaker/voice differences dominate unless a voice-normalised embedding is used. Useful for ranking, not accepting. |
| Acoustic checks | duration, voicing, formants, centre of gravity, burst/VOT | Standard phonetics, deterministic, no model needed | Reliable class-level checks; do NOT tell you which stop (p vs t vs k beyond burst spectrum) without a reference. |

Acoustic checks we should implement (Praat/parselmouth or librosa). Values from standard phonetics; exact thresholds are GUESSES until tuned on the 24 human letter clips and the teacher-approved takes:

| Class | Check | Starting threshold (GUESS) |
|---|---|---|
| Any | duration after trimming silence | stops 0.30-0.55 s; continuants 0.55-0.90 s; h 0.35-0.60 s |
| Any | leading silence < 80 ms, ends in decay not cut-off; peak -3 dBFS, loudness about -18 LUFS | guess |
| Any | no second syllable/energy burst after the target (energy envelope has one main segment) | guess |
| Stops | burst present (short high-energy transient), then short release; release vowel shorter than 40% of clip | guess |
| Voiced/unvoiced | voiced (b d g v z m n l r vowels): F0 present >85% of the voiced frames, harmonics-to-noise > ~5 dB. Unvoiced (p t k s f sh h ch th): little periodicity in the main portion | guess |
| v, z | buzz throughout; **no vowel formant structure at the end** (F1/F2 stable vowel-like tail = fail). Frication noise above ~3 kHz must be present | guess |
| s | spectral centre of gravity high (well above 4 kHz); sh lower (about 2.5-4 kHz); f low-energy, flat; th flat, weak | UNVERIFIED values from general phonetics, not found in my searches |
| Vowels | F1/F2 inside a window around the Peterson & Barney 1952 means (/i/ male about 270/2290 Hz; female values higher; use same-sex data, https://www.cs.princeton.edu/courses/archive/spr99/cs325/formants.html, https://www.fon.hum.uva.nl/praat/manual/Create_formant_table__Peterson___Barney_1952_.html). UK vowels differ from US; take windows from our own approved/human clips. | +-1 SD or ~15% |
| h | breath only: no F0 track, noise across the spectrum, no vowel formants | guess |
| Letter name | Whisper + a wav2vec2 IPA pass: output must not contain the letter name ("ɛs", "biː", "diː"...) | zero tolerance |

Suggested gate order: (1) acoustic rules reject obviously wrong length / voicing / extra syllable; (2) Whisper rejects letter names and real words; (3) phone recogniser must put the target IPA in its top 3 (loose, because it is only 58% top-1 on real audio); (4) embedding distance to the human reference must be inside the range seen among known-good clips for that sound. Anything that passes goes to humans. Anything that fails is dropped. **Machines cannot approve.**

### 2.2 Human review protocol (the real gate)

What already works: the teacher listens on the Voice Check page and marks one Correct/Wrong per sound; review pages must be simple, big letter, "should say /x/ as in word", no jargon (teacher ruling 12-08).

Proposed protocol (design decisions are ours; standards cited only where they apply):

1. **Items:** every one of 44 sounds, per accent (UK, US) and per voice. Each shown as: reference name hidden, button play, one **Correct / Wrong** choice, optional note. Keep the "should say" label.
2. **Takes:** generate 5 takes per sound (different seeds / light variation), automatic gates cut them to the best 2-3, human hears 2-3. The sound is approved when the chosen take is marked Correct by every listener. Ship exactly the approved take file (hash it), never "the model" generically, because a model can give a wrong take later. Also run a final check on 3 random takes per sound at release (a "regression" sample) since the product will call the model, not play fixed clips. GUESS: 5 takes, 3 shown.
3. **Blind A/B against the human reference:** for each sound play model clip and human clip in random order (hidden labels), listener picks "which one is correct / are both correct / neither". A model clip passes if listener marks it Correct and does not prefer the human reference as the only correct one. Only possible where a human reference exists (24 letters + ReadingCraft internally for all 47). For the rest, rely on Correct/Wrong plus a second listener.
   - Internal-only: ReadingCraft may be used as the private blind reference in our own listening tests (never shipped, never trained on).
4. **Listeners:** minimum **2 independent trained listeners** (the phonics teacher + one more teacher or phonetically trained person). GUESS. Both mark every item without seeing each other's votes. Disagreement items go to a third person or are rejected (conservative rule: reject).
5. **Agreement:** report Cohen's kappa (2 raters) or Krippendorff alpha for Correct/Wrong across all items. Target kappa >= 0.7 (GUESS; common rule of thumb "substantial" 0.61-0.80). I found no source for kappa in my searches; this is general statistics knowledge, UNVERIFIED here. Also include 3-4 duplicate items (same file twice) and 3-4 known-wrong clips (Jugnu clips) as listener checks. A listener who calls a known-wrong clip Correct is excluded. This mirrors the MUSHRA hidden-reference screen below.
6. **Standards that truly apply:**
   - ITU-R BS.1534 (MUSHRA, https://www.itu.int/dms_pubrec/itu-r/rec/bs/R-REC-BS.1534-3-201510-I!!PDF-E.pdf) applies to intermediate audio *quality* (codecs). Reusable ideas: hidden reference, anchors, listener screening (a common rule excludes listeners who rate the hidden reference below 90 on more than 15% of items, per Wikipedia summary https://en.wikipedia.org/wiki/MUSHRA). It does NOT fit our question ("is this the right sound?") because MUSHRA rates quality, not phoneme identity. Use only the screening idea.
   - ITU-T P.800 ACR also rates quality; one-play-only (Wikipedia summary). Not a fit.
   - A TTS-evaluation paper (arXiv 2411.12719, "Rethinking MUSHRA") discusses modern issues; one TTS study said more than 30 listeners x 30 utterances were needed for >95% correlation with a full panel (secondary source). That is for **mean quality scores across systems**, not our go/no-go approvals of 44 items, so 2-3 expert listeners are the right size for us.
   - CAPT (computer-assisted pronunciation training) literature uses expert labellers with an agreement statistic; the speechocean762 set was scored by several experts. I did not retrieve the exact protocol. UNVERIFIED details.
7. **Record:** keep verdict files per review round (file name = round id, accent, sound, take hash, rater id as a code, verdict). The earlier scratchpad verdicts were lost; keep this in the repo.

### 2.3 Reading-science evidence: what a correct modelled phoneme is

| Point | Source (URL) | What it says |
|---|---|---|
| Pure sounds, no added schwa | Lancashire Primary Literacy phonics booklet, https://www.lancashire.gov.uk/media/933477/phonics-booklet.pdf | phonemes should be a pure, clean sound; extra schwa makes blending hard ("cuh-a-tuh"). Secondary summary of DfE-era practice. |
| Pure sound = say /f/ not "fuh" | Twinkl pure sound page https://www.twinkl.com/teaching-wiki/pure-sound | no extra sound added at the end (secondary source) |
| Letters and Sounds (DfE 2007) | https://assets.publishing.service.gov.uk/media/5a7aa7b6e5274a34770e630c/Letters_and_Sounds_-_DFES-00281-2007.pdf | The primary document. I did **not** read its text on stop vs continuous or schwa. UNVERIFIED claim until read. Note the DfE no longer lists it as a full SSP programme (Tes 2021). |
| Jolly Phonics | https://jollylearning.com/resources/audio-and-video-resources/42-letter-sounds-video ; https://content.jollylearning.com/resources/jolly-phonics/teachers-guide/letter-sound-pronunciation | Official audio/video: 42 sounds, each said clearly twice (like our human clips) before an example word. A Jolly teacher's book reportedly notes that stops (b, d) carry a short schwa and continuous sounds (s, f, m) do not (via search summary; exact text not read, UNVERIFIED). This matches the teacher's "short breathy vowel release" on stops. |
| Stops vs continuous | https://whatihavelearnedteaching.com/stop-sounds-vs-continuous-sounds/ | Stops (b c d g p t k j): short burst, avoid schwa. Continuous (m s f l r n v z): can be held/stretched, easier to blend. Teacher blog, not peer reviewed. |
| Voicing error "puh" | Colorado Dept of Education, https://www.cde.state.co.us/coloradoliteracy/consonant_vowel_phonemes | stops cannot be made continuously; adding voicing to unvoiced sounds ("puh" for /p/) is a common error |
| Some sounds need a small vowel to be heard | Bug Club pronunciation guide (via search summary) | clean sound easier to blend (/c/ /a/ /t/ vs /cuh/ /a/ /tuh/); some sounds cannot be heard clearly in isolation without a small schwa |
| Read Naturally tip | https://readnaturally.com/phonics-sounds | teach w as /oo/ and y as /ee/ to avoid the schwa |
| UFLI, Reading Rockets | not found in my searches | UNVERIFIED; if needed read the UFLI Foundations teacher manual and Reading Rockets phonemic awareness pages directly |

What this means for the spec: reading science says the *ideal* is a pure sound with no vowel. Stops physically cannot be pure, so the accepted compromise (and our teacher's ruling) is a minimal breath-like release, never a clear "uh"/"oo" and never a letter name. Continuants are held just long enough to hear (0.65-0.8 s for her), voiced ones stay voiced and fricatives do not gain a vowel.

### 2.4 Proposed "definition of done" for model v1

Numbers marked GUESS are mine; the rest come from the teacher rulings.

| # | Criterion | Target | Basis |
|---|---|---|---|
| 1 | Teacher approval: UK woman voice | **44/44 Correct** from the phonics teacher, 2 listeners agree | ruling; 34/46 today with TTS |
| 2 | Teacher approval: US woman voice | **44/44 Correct** from a US-trained listener plus the same teacher | Kamal asked for both |
| 3 | Letter-name rate | **0** in 5 takes x 44 sounds x 2 accents (440 clips), by Whisper AND a human listen | ruling |
| 4 | No lead-in / tail | no leading letter name, stutter or second syllable in any take | ruling |
| 5 | Repeatability | at least 4 of 5 random takes per sound are Correct (a model that is right only some of the time is not done) | GUESS |
| 6 | Stops length | 0.30-0.55 s, release not a full vowel | ruling 0.4-0.5; band is GUESS |
| 7 | Continuants length | 0.55-0.90 s | ruling 0.65-0.8; band is GUESS |
| 8 | v, z | pure buzz, automatic check finds no vowel tail in 100% of takes | ruling |
| 9 | h | breath only, no voicing in 100% of takes | ruling |
| 10 | Per-class acoustic gates (section 2.1) | 100% pass on the final shipped takes | GUESS thresholds, tuned on the 24 human clips |
| 11 | Blind A/B vs human reference (letters where we have one) | model clip judged Correct on all 24; not systematically picked as the "wrong" one | design |
| 12 | Listener agreement | kappa >= 0.7 between the 2 listeners | GUESS |
| 13 | Size | **under 30 MB** for model + vocoder (fits the 16.9 MB Whistle scale; PWA offline cache) | given in task |
| 14 | Speed | real-time factor under 0.3 on a low-end Android CPU (for a 0.5 s clip: under 150 ms to first audio is ideal). Test on Kamal's cheapest Android | GUESS; device not yet chosen |
| 15 | Offline | runs in browser (WASM/ONNX) or on-device without network | project rule: nothing leaves the device |
| 16 | Data/licence clean | no ReadingCraft audio in training; every training clip licensed (human AK2 approved public; ElevenLabs River use needs checking) | legal |
| 17 | Child check | 3 child playtest, no confusion between sounds | existing plan (3-day playtest) |
| 18 | Release control | shipped takes hashed; any change re-listened by the teacher | process |

Rule of thumb for the author: reaching rows 1-4 is the whole product; rows 5-18 are the proof that it will stay right.

### 2.5 Open questions and next steps

1. Recover or recreate the 12 unapproved UK sounds list (the verdict files were in a scratchpad now gone) before training; they are the hardest targets.
2. Record more human data: AK2 has no J, Z, digraphs, vowel teams, r-vowels. Ask the teacher to record the 20 missing sounds (single utterance each) so every sound has one human reference and a training/test sample.
3. Check the phone recogniser's top-1 on the **human** clips (24 letters) as a baseline before using it as a gate. If it is below ~60% it is only a letter-name/garbage detector.
4. Read Letters and Sounds Phase 1/2 and the UFLI manual directly to replace the UNVERIFIED rows in 2.3.
5. Build the Voice Check page into the review tool for v1 (blind order, 2 raters, duplicates, kappa output).

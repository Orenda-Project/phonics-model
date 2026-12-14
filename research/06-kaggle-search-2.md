# Kaggle search, round 2 (2026-12-14)

Method: 180+ search queries on Kaggle (datasets and competitions), about 1,800 unique hits scanned by title, about 45 inspected with metadata and file lists. No audio was downloaded. Everything below comes from Kaggle metadata, file names and file sizes. "Not verified" means I could not see inside without downloading.

## Short answer

Kaggle has no real "isolated English letter sounds" dataset beyond what you already have. Almost everything is words or sentences. The honest finds are:

Top 5 to download (in order):

1. **tnguynthnh142/speechocean762** - 520 MB - CC BY 4.0 (as stated on Kaggle; matches the original). 5,000 English sentences from 250 Mandarin-L1 speakers, half of them children, with phone-level pronunciation scores (0-2 per phone), word scores and phone transcripts. This is the only Kaggle set with children's voices AND per-phone correctness labels. Use: C (cut phones from children using the phone timings or forced alignment) and labels for the listener's "correct / not correct". Caveat: sentences, not isolated sounds; Mandarin accent only. Two other copies exist (annho0e/speechocean, MIT tag; tthieu0901/speechocean762, licence "unknown"). Use the CC BY 4.0 copy.
2. **ayush10100/phoneme-sound-collection** - 1.2 MB - GPL-3.0. 43 mp3 files named after ARPAbet phonemes (A, AA, AE, AH, B, CH, D, DH, EH, ER ... ). File sizes are tiny and uneven (6 KB to 67 KB), so these are single short sounds. This is the only isolated-phoneme set I found besides Chaski. Origin unknown (no description; GPL-3.0 hints it was copied from a GPL project, possibly a synthesiser). Whether the stops (/b/, /g/) carry an added vowel is not verified. Download it first because it is 1 MB; listen before trusting. Use: A (listener positives or speaker reference), possibly E. Licence risk: GPL-3.0 on audio is unclear and the owner may not hold the rights.
3. **roynjuguna/early-literacy-screening** - 5.96 GB (about 50,000+ wav files, folders `smoke/`, `train_audio_N/`, plus `submission_format.csv`) - MIT as stated. File layout (random 6-letter ids, submission_format.csv) looks like a re-upload of a competition on early-reading screening for young children (tasks in such tests are letter names, letter sounds, nonsense words). Not verified: what the tasks are, whether labels (train_labels.csv) are included, and who owns the data. MIT is probably the uploader's tag, not the data owner's. Could be the best children's isolated-sound source (A, B, C) or could be nothing. Download only one `train_audio_N` folder first if the server allows it, check, then decide. Treat licence as unresolved.
4. **lopure/hindi-a-z-and-digits1-74-multi-speaker-dataset** - 16 MB - CC BY-NC-SA 4.0. 5 adult speakers (Indian), 100 wavs each: the 26 English letters spoken as letter NAMES ("ay bee see") plus Hindi digits. Use: B (letter-name negatives for the listener; a child who says "bee" instead of /b/). Very small, non-commercial licence, so only for research / internal training.
5. **tuhuutuong/l2-arctic** (805 MB wav, licence tag "unknown"; original L2-ARCTIC is CC BY-NC 4.0) plus **hongvitchugo/l2-arctic-labels** (1 MB, apache-2.0 tag, train/dev CSVs with phone sequences and times). L2-ARCTIC: 24 adult non-native speakers (Hindi, Arabic, Mandarin, Korean, Spanish, Vietnamese), manual phone-level annotation with mispronunciation tags in the original. Use: C and B (adults, phones with timings, real "wrong sound" examples). If you want the TextGrid annotations themselves, the full copy is omzack/l2arctic-speech-corpus (7.6 GB, CC BY-NC 4.0); I could not see whether the 805 MB copy includes them.

Approximate total for the five: 0.52 + 0.001 + 5.96 + 0.016 + 0.805 + 0.001 = about 7.3 GB. Without early-literacy-screening: about 1.35 GB.

Competitions: nothing usable for this job (see end).

## Ranked table of everything worth considering

| Rank | Kaggle ref | Size | Licence on Kaggle | What the audio is | Speakers | Labels | Source / flags | Use |
|---|---|---|---|---|---|---|---|---|
| 1 | tnguynthnh142/speechocean762 | 520 MB | CC BY 4.0 | English sentences read aloud | 250 (125 children, 125 adults), Mandarin L1 | phone, word and sentence scores | Copy of speechocean762 (SpeechOcean / Xiaomi). Fine to use. | C, label scheme for listener |
| 2 | ayush10100/phoneme-sound-collection | 1.2 MB | GPL-3.0 | 43 very short phoneme clips (mp3), ARPAbet names | unknown, likely one synthetic or one human voice | file name = phoneme | Origin unknown; no description. Check by ear. | A (maybe) |
| 3 | roynjuguna/early-literacy-screening | 5.96 GB | MIT (doubtful) | Short wavs, probably children doing early-reading tasks | unknown, probably children | unknown (not verified) | Looks like a competition re-upload; ownership unclear | A, B, C if real |
| 4 | lopure/hindi-a-z-and-digits1-74-multi-speaker-dataset | 16 MB | CC BY-NC-SA 4.0 | English letter NAMES A-Z, plus Hindi digits | 5 adults, Indian | speaker only (folder) | Hobby set; NC | B |
| 5 | tuhuutuong/l2-arctic + hongvitchugo/l2-arctic-labels | 805 MB + 1 MB | unknown / apache-2.0 tags | ARCTIC sentences read by non-native adults | 24 adults (6 L1s incl. Hindi) | phone labels and times in CSV; original has mispronunciation tags | Re-upload of L2-ARCTIC (CC BY-NC 4.0, Iowa State / Texas A&M). Tags on Kaggle do not match the original. | C, B |
| 6 | mirfan899/kids-speech-dataset | 984 MB | GPL-2.0 | NNCES children reading words, resampled to 16 kHz mono | non-native children | none | Re-upload of NNCES, which you already use. Skip unless you want the 16 kHz copy. | C (duplicate) |
| 7 | mzcflusazzzzz/word-track-children-speech | 8.3 GB | CC0 (doubtful) | Children's speech, flac, random ids (`audio_part_0/audio/U_...flac`) | children (age unknown) | none seen in the first page; not verified | Looks like a re-upload of a children's speech competition "word track". CC0 tag is very likely not from the data owner. Large. | C, only if licence checked |
| 8 | kynthesis/vctk-corpus (also pratt3000/vctk-corpus, 11 GB) | 11 GB | not checked (original CC BY 4.0) | ~110 adult speakers reading sentences; many accents | adults | text only | Copy of VCTK (Edinburgh). | D (clean adult voices for the speaker) |
| 9 | storyhack/karen-us-female-tts-dataset | 1.6 GB | CC0-1.0 | One US female audiobook voice (LibriVox, public domain), TTS-ready | 1 adult | transcripts | Clean licence. Book prose, not sounds. | D |
| 10 | rtatman/speech-accent-archive | 907 MB | CC BY-NC-SA 4.0 | 2,100+ people reading the same paragraph | adults, 177 countries (many Urdu, Hindi, Punjabi) | speaker bio only | Copy of GMU Speech Accent Archive | C (adult phones by forced alignment), South Asian accent coverage |
| 11 | kushal1506/svarah (also vishalthehuman/svarah, shlokparekh08/svarah-real-audio) | 918 MB | MIT tag | Indian-accented English speech with transcripts | 117 Indian adults | text | Copy of Svarah (AI4Bharat); original is CC BY 4.0 | C, accent match |
| 12 | imsparsh/accentdb-core-extended | 6.7 GB | CC BY-NC 4.0 | Same words/sentences read by Indian-language and native English speakers | 8 Indian non-native + native | accent labels | Copy of AccentDB | C, D |
| 13 | omzack/l2arctic-speech-corpus | 7.6 GB | CC BY-NC 4.0 | Full L2-ARCTIC with TextGrids | 24 adults | manual phone annotation, mispronunciation tags | Original data | C, B (use instead of rank 5 if you want TextGrids) |
| 14 | jbuchner/spokenverbs | 365 MB | CC-BY-SA-4.0 | Single-syllable English verbs made by espeak with varied phonemes, pitch, speed | synthetic | phoneme strings via dictionary | Synthetic (espeak) | D-ish (synthetic, low quality) |
| 15 | sukanto/isolet-spoken-letters-of-alphabet | 40 MB | CC0-1.0 | UCI ISOLET: 150 adults saying each letter NAME twice, but only as 617 numeric features (no audio) | 150 adults | letter | Copy of UCI ISOLET (Cole and Fanty) | E for audio; only useful for feature-level letter-name negatives |
| 16 | jackvial/freespokendigitsdataset (FSDD) and others | 16 MB | not checked | Digits spoken in English | 6 adults | digit | Copy of FSDD (CC BY-SA 4.0 originally) | B-ish (short isolated words, "one", "four") |
| 17 | yashdogra/speech-commands, sylkaladin/speech-commands-v2 | 2.4 GB | not checked (original CC BY 4.0) | 1-second English words, 35 words; includes the spoken numbers and "bed, bird, cat" | thousands of adults and some kids, phone mics | word | Copy of Google Speech Commands v2 | B (negatives, phone-quality background) |
| 18 | danielrosehill/spoken-acronym-speech | 32 MB | CC BY 4.0 | Sentences with acronyms spoken letter by letter, 99 takes | 1 adult | text | Mirror of a Hugging Face set | B (letter names inside sentences; tiny) |

## Checked and rejected

- chaskiandroid/the-chaski-phoneme-project, NNCES, colabsss/english-speech-pronunciation-assessment-dataset, jawadarshad/us-pronunciation-of-various-english-words: already known, not repeated.
- nltkdata/timitcorpus, mfekadu/darpa-timit..., tommyngx/timit-corpus, dodger23/timit-corpus, shilou/timit-v2, bnarayanareddy/timit-dataset, makimon/timitm, and ~8 more TIMIT copies: E for us. TIMIT is LDC-licensed; adults only; sentences; copies on Kaggle are unlicensed re-uploads. Do not use.
- nexdatafrank/american-children-speech-data: commercial sample, only 1 file public ("unknown" licence). E.
- kodaliradha20phd7093/nonnative-children-speech-mini-corpus: same family as NNCES.
- jonascarvalho/brazilian-portuguese-phonemes-audio, mazinali1990/arabic-alphabet-speech-dataset, alharthalhajhussein/arabic-letters-as-audio-data, shayanalishaikh/sindhi-alphabet-audio-dataset, jabirmuktabir/hijaiyah-fathah-dataset, sabermalek/pcvcspeech (Persian CV syllables): wrong language.
- abdelmonemhatem/tts-mispronunciation-detection, abdelrhmansalah22/arabic-speech-mispronunciation-detection-dataset: Arabic. E.
- ziya07/english-pronunciation-error-detection-dataset, ziya07/ai-driven-english-proficiency-dataset, colabsss/oral-english-pronunciation-dataset, zayn1999/oral-english-pronunciation-dataset, kartikeybartwal/pronunciation-scoring, kartikeybartwal/speech-content-fluency-and-pronunciation-scores, ziya07/biosensor-oral-english-pronunciation-data, acharyakamal/automatic-pronunciation-mistake-detector: tables (0 to 42 MB), many look synthetic; no audio or no phone labels. E. (ziya07/college-oral-english-pronunciation-dataset-coepd, 907 MB CC0, is a file-list copy of the Speech Accent Archive mp3s with a different title; treat as a duplicate with a doubtful licence.)
- davidthomastran/l2-arctic-en-mdd-with-nationality-catogorization: access denied.
- tuhuutuong/l2-arctic and tnguynthnh142/l2-arctic1: copies; see rank 5/13.
- tthieu0901/speechocean762, annho0e/speechocean, longhiphm/phi4-v4: duplicates of rank 1 or derived models.
- Emotion sets (RAVDESS, SAVEE, TESS, CREMA-D, EmoDB, JL corpus, ASVP-ESD, MESD, C-BESD children bilingual emotion): sentences, acted emotion; C-BESD has children but emotional phrases in other languages. E.
- Dysarthria: UASpeech, TORGO copies (aryashah2k, pranaykoppula, ssrnaproject...), iamhungundji/dysarthria-detection, aldol07, sushreesubhakankhi/combined-severe-dysarthric-dataset-v1: adults with speech disorders, words and commands, restricted terms (UASpeech/TORGO). The UASpeech word list includes the radio alphabet and digits, but it is dysarthric adult speech. E (maybe later as hard negatives).
- Stuttering: SEP-28k and UCLASS copies: podcast clips, not children's sounds. E.
- Parkinson / voice pathology / Coswara / VOICED / SVD (sustained vowels /a/ /i/ /u/): sustained vowels from adults, medical. VOICED and SVD are free but German/Italian adult medical voices, no English phonics. E (A at a stretch for vowel quality only).
- Speech Commands copies (neehakurelli, luantm, bharatsahu, nikhilkushwaha2529, olegmazko ...), AudioMNIST and its 14 noisy variants, FSDD copies, Free Spoken Digit variants, Arabic/Turkish/Wolof/Twi commands: words/digits only. Only the standard Speech Commands v2 copy kept as B (rank 17).
- jbuchner/synthetic-speech-commands-dataset: espeak TTS counterparts of Speech Commands. E.
- LJSpeech (20 copies), LibriTTS (20 copies), LibriSpeech copies, M-AILABS, VCTK variants, Mozilla Common Voice copies (EN, FR, HI, UR, PS...), TEDLIUM copies, CMU ARCTIC (mrgabrielblins, jitendrakdhiman): adult read speech. Fine as D but huge; only VCTK and Karen kept in the table. LJSpeech is a single speaker (public domain) and could also serve D; many Kaggle copies. Common Voice copies are huge and unlicensed re-uploads with no phone labels.
- fredrelec/ljspeech-alignments-phoneme-frame (6 MB, CC0): phone frame alignments for LJSpeech only; can serve as training labels for an aligner, no audio. Marginal.
- a24998667/espeak-librispeech (19 GB), fredrelec/*espeak* models: phoneme-label sets or model checkpoints on LibriSpeech; too large, wrong target.
- danielrosehill/* (general-english-read-aloud 4 GB, tech-vocabulary 5.5 GB, homophone-context 57 MB, irish-english-dictation, whispered-english etc.): one adult reading sentences, Irish accent. CC BY 4.0. E (homophone set is words in sentences; minor B).
- storyhack/kara-s-us-english-tts-dataset: same as Karen, another voice. D.
- picovoice/wake-word-benchmark, bharvadayash/jarvis-wake-word, tomasbebra/keyword-spotting-full, ghannikhan/wake-word...: wake words. E.
- rtatman/corpus-of-bilingual-childrens-speech: 0 MB metadata only (no audio). E.
- rtatman/cmu-pronouncing-dictionary, nikhil1998/arpabet-seq-dictionary, cath4444/graphemes-to-phonemes, coldfir4/arpabet, schwartstack/english-phonetic-and-syllable-count-dictionary, flya53/phoible-phoneme-database, reppic/cmu-pronunciation-dictionary: text only. Useful for text-side word lists, no audio. E for audio.
- timrie/phoneme, richardcao1/phonemes, khalidamiralam/phoneme, maochengqiu/phoneme-data (4 GB npy), fatemehroosta/phoneme, divx1979/phoneme-imb-class: names say "phoneme" but they are UCI ML tables or feature arrays, not audio. E.
- stellaqueesns/steheai: 124 x 5 s personal RVC training clips, licence "other". Unknown content. E.
- swaysmane/cythora-glyph-combos: invented-language images. E.
- amritvirsinghx/gender-prediction-from-name-pronunciation (Name Phonics): text. E.
- mohamadi8/arabic-tts-final-phonemes, nallaguntlavamshi/phonemedf (75 GB, deepfake), various Hindi/Tamil/Telugu/Bengali sets: other languages. E.
- thilinal5/sinhala-pronunciation-evaluation-metrices, levin2023/parle-french..., abdullahkhansherwani/qdat-bench and tajweed sets: other languages. E.
- shortg/jasper, shortg/janonspeech: Japanese nonsense words (CC BY-NC-ND 4.0). Wrong language; NND forbids derivatives. E.
- infobayai/*, macgence/*, techsalerator/*: commercial samples (small, call-centre, "sound and audio data in <country>"). E.
- Hindi/Urdu speech sets (hazrat, bitlord, hidayatzeb, ibtehajkhan/ur-speech, cookiefinder Common Voice Urdu, zeroaishazero/urduaudiodigit): Urdu, not English. Only useful if you later need Urdu-accent phone behaviour. E.
- polly42rose/indian-accent-dataset (4 GB), himanshu9648/english-accent-classification-dataset, shlokparekh08/indian-english-fake-audio, responsibleailab/accent-classification-dataset-ghana: accent classification sets, sentence level, unclear provenance. E.
- Sign-language and handwriting letter sets (ASL alphabet, many): not audio. E.
- Competitions: see below.

## Competitions checked

| Competition | What it is | Usable? |
|---|---|---|
| tensorflow-speech-recognition-challenge | Speech Commands v1 as train.7z (1.1 GB) and test.7z (2.6 GB); 2018, ended | Same data as Speech Commands (CC BY 4.0). Needs rule acceptance. Only B-type short words. Not worth it over the dataset copy. |
| iqra-eval | Arabic Quran mispronunciation | Wrong language. E |
| phonetics-en-2019 | Text files (train.txt, test.csv), no audio | E |
| 11-785 hw p2 (phoneme mapping) series, hw3p2asr | CMU course homework on LibriSpeech phoneme labels; data only for enrolled students | E |
| keyword-spotting-mipt-2022 to 2025 | Class competitions, small | not inspected; E |
| bengaliai-speech, kinyarwanda ASR, afri-voices | other languages | E |
| cvpr-2026-the-first-ai-children-challenge | not speech | E |

No child-speech, pronunciation or phoneme competition with open English audio exists on Kaggle today. The only hint of one is the early-literacy-screening re-upload above (rank 3), which is a dataset, not a live competition.

## Gaps this search did not fill

- No Kaggle dataset of English letter-sound recordings (/b/ /s/ /sh/ ...) with many speakers. The best chances are rank 2 (43 phonemes, one voice) and rank 3 (unverified).
- No Kaggle set of children saying single English phonemes.
- No Kaggle Pakistani-English children's speech.

## Queries run (about 185)

Round 1 (62): phoneme; phonemes audio; isolated phoneme; phonics; letter sounds; alphabet sounds; alphabet pronunciation; ABC audio; spoken letters; spoken alphabet; consonant vowel syllables; vowel recordings; vowel formants; Hillenbrand vowels; Peterson Barney; TIMIT; phone recognition; mispronunciation; pronunciation scoring; speechocean762; L2-ARCTIC; child speech; children speech; kids speech; MyST children; speech sound disorder; speech therapy; articulation; apraxia; stuttering; lisp; minimal pairs; phonetic; IPA audio; speech commands; spoken digits; AudioMNIST; nonsense words; pseudowords; read aloud children; reading assessment audio; oral reading fluency; dyslexia audio; common voice single word; isolated words english; keyword spotting; child vocalization; tongue twisters; fricatives; plosives; nasals; sibilants; syllables; forced alignment; accent archive; Indian English speech; Pakistani English speech; Urdu speech; english letters audio; phoneme recognition; speech emotion children.

Round 2 (86): pasketti; children speech recognition; phonetic track; kids audio; child voice recordings english; english children read words audio; preschool speech; toddler speech; babble; phoneme classification audio; phoneme audio english; english phonemes wav; IPA phonemes dataset audio; speech sounds; speech sound; single letter audio; letter audio wav; alphabet audio english; english alphabet spoken; a b c d spoken letter recordings; vowel sounds audio; consonant sounds; English vowels; vowel classification; vowel formant; voice vowel /a/ /i/ /u/; pronunciation; pronunciation assessment audio; pronunciation error; word pronunciation audio; english words pronunciation wav; L2 English speech; non-native english speech; accented english; learner english speech; english learners speech; ESL speech; speech corpus english; text to speech english corpus; LJSpeech; LibriTTS; tts dataset english; phoneme alignment; textgrid; montreal forced aligner; arpabet; CMU arctic; isolated word recognition; word audio dataset; one second audio; tiny audio classification; Google speech commands letters; sound alphabet; voice alphabet; phonological; dysarthria; UASpeech; TORGO; speech disorder children; language impairment; autism speech; hearing impaired speech; deaf speech; reading fluency; reading aloud; oral reading; literacy; early literacy; phonemic awareness; English lessons audio; ESL audio; kindergarten; singing alphabet; nursery; Indian English; Hindi English speech; Pakistan speech; Urdu english accent; Punjabi speech; South Asian speech; Svarah; Common Voice English; mozilla common voice; tedlium; voxforge; speaker accent English.

Round 3 (41): spoken english alphabet A to Z; English letters recorded; phoneme sound mp3; ARPAbet audio; espeak; voice cloning phonemes; sight words; CVC words; phonics words audio; early literacy screening; literacy assessment children audio; letter naming fluency; nonword repetition; word repetition children; children pronunciation; child english pronunciation; child mispronunciation; speech delay; speech impairment children; children's speech corpus; CMU kids; CSLU; Speechocean; phone level scores; GOP pronunciation; accent english non-native phoneme annotations; Hindi accent English words; Arabic accent English; Chinese accent English speech; Mandarin English speech; isolated vowels; sustained vowel; voice quality vowel a; fricative; sibilant s sh; sound classification human voice; human voice sounds; vocal sounds; beatbox; mouth sounds; phonation; syllable audio; CV syllable; consonant.

Competition queries (12): speech; children; pronunciation; audio; pronounc; phonetic; phoneme; kids; keyword spotting; child; voice; asr; reading; alphabet; word.

Scratch files (metadata only): /tmp/claude-1000/s/305642130852/scratchpad/kaggle_search/

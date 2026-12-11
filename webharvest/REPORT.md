# webharvest: isolated phonics sounds from the open web (not YouTube)

Date: 2026-12-11. Tier: research (internal, on spark only, never shipped, never in git). Nobody has listened to any clip yet.

## What was found

227 clips from 7 sources, 12 speaker labels, covering all 47 sound ids. About 36 web searches and 15 page fetches. Files live on spark in `~/kamal/phonics-model/webharvest/clips/<spk>/<sid>_<n>.wav` (mono, 22050 Hz, 16-bit, silence trimmed, peak-normalised to -6 dBFS). Data used about 20 MB; the Python environment (torch, whisper) took another 1.6 GB.

| source | clips | sounds | speakers | clips with no auto flag |
|---|---|---|---|---|
| GitHub Viral169/SoundScript-Alphabet-Sound-Kit | 25 | 25 | spk_g002 | 0 |
| GitHub bblodget/Letter_Sounds | 19 | 19 | spk_g001 | 1 |
| Newcastle University IPA Online (audio from vowel videos) | 18 | 13 | spk_n001, spk_n002 | 2 |
| PolyU ELC Sounds Pronunciation | 45 | 45 | spk_p001 | 4 |
| Read Naturally Phonics Sounds | 47 | 46 | spk_r001 | 2 |
| Wikimedia Commons IPA clips | 43 | 35 | spk_w001, spk_w002, spk_w003, spk_w004, spk_w005 | 2 |
| jbdowse.com IPA Charts with Audio | 30 | 30 | spk_j001 | 0 |

Coverage per sound per source (also `coverage.csv`):

| sound id | ReadNat | PolyU | jbdowse | Wikimedia | Newcastle | gh-LS | gh-SS | total |
|---|---|---|---|---|---|---|---|---|
| stop-p | 1 | 1 | 0 | 0 | 0 | 1 | 1 | 4 |
| stop-b | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 6 |
| stop-t | 1 | 1 | 0 | 1 | 0 | 1 | 1 | 5 |
| stop-d | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 6 |
| stop-ck | 1 | 1 | 0 | 1 | 0 | 0 | 1 | 4 |
| stop-g | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 6 |
| stop-j | 1 | 1 | 0 | 1 | 0 | 1 | 1 | 5 |
| digraph-ch | 1 | 1 | 0 | 2 | 0 | 0 | 0 | 4 |
| cons-w | 1 | 1 | 0 | 2 | 0 | 0 | 1 | 5 |
| cons-y | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 6 |
| extra-qu | 1 | 0 | 0 | 0 | 0 | 1 | 1 | 3 |
| extra-x | 1 | 0 | 0 | 0 | 0 | 1 | 1 | 3 |
| cons-f | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 5 |
| cons-s | 1 | 1 | 1 | 2 | 0 | 0 | 1 | 6 |
| digraph-sh | 1 | 1 | 1 | 2 | 0 | 0 | 0 | 5 |
| digraph-th-quiet | 1 | 1 | 1 | 2 | 0 | 0 | 0 | 5 |
| cons-v | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 6 |
| cons-z | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 6 |
| digraph-th-voiced | 1 | 1 | 1 | 2 | 0 | 0 | 0 | 5 |
| digraph-zh | 0 | 1 | 1 | 2 | 0 | 0 | 0 | 4 |
| cons-h | 1 | 1 | 0 | 1 | 0 | 1 | 1 | 5 |
| cons-m | 1 | 1 | 1 | 1 | 0 | 0 | 1 | 5 |
| cons-n | 1 | 1 | 1 | 2 | 0 | 1 | 1 | 7 |
| digraph-ng | 1 | 1 | 1 | 1 | 0 | 0 | 0 | 4 |
| cons-l | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 6 |
| cons-r | 1 | 1 | 1 | 1 | 0 | 1 | 1 | 6 |
| short-a | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 7 |
| short-e | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 7 |
| short-i | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 7 |
| short-o | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 7 |
| short-u | 1 | 1 | 1 | 1 | 2 | 0 | 1 | 7 |
| short-oo | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 5 |
| long-a | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 2 |
| long-e | 1 | 1 | 1 | 1 | 2 | 0 | 0 | 6 |
| long-i | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 2 |
| long-o | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 2 |
| long-oo | 2 | 1 | 1 | 1 | 2 | 0 | 0 | 7 |
| aw-au | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 5 |
| oi-oy | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 2 |
| ow-ou | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 2 |
| r-ar | 1 | 1 | 1 | 1 | 2 | 0 | 0 | 6 |
| r-or | 1 | 1 | 1 | 0 | 1 | 0 | 0 | 4 |
| r-er | 1 | 1 | 1 | 1 | 2 | 0 | 0 | 6 |
| r-ear | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 2 |
| r-air | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 2 |
| schwa | 1 | 1 | 1 | 1 | 1 | 0 | 0 | 5 |
| r-ure | 1 | 1 | 0 | 0 | 0 | 0 | 0 | 2 |

## Kept sources (7)

1. **Read Naturally "Phonics Sounds"** (readnaturally.com/phonics-sounds). One mp3 per phoneme in a US-style phonics set ("b ... bell"). I cut the first segment before the example word, only when a clean pause (0.15 s or more) separated them. 47 clips, 46 sounds (no /zh/). Terms: none stated, footer says "All rights reserved". Research only. Speaker: one adult voice is assumed (label spk_r001); the site does not say.
2. **PolyU English Language Centre "Sounds Pronunciation"** (elc.polyu.edu.hk/sounds). One mp3 per IPA symbol, 44 English phonemes, British. 45 clips (the /ɔː/ file is used for both aw-au and r-or, so it counts twice). Terms: none stated. Research only. One voice assumed (spk_p001).
3. **jbdowse.com "IPA Charts with Audio"**. One phonetician; consonants "by itself" files, vowels on their own. 30 clips. p, t, k, h, w, ch, j have no stand-alone file. Terms: none stated, (c) the author. Research only (spk_j001).
4. **Wikimedia Commons IPA clips** (resolved through the en.wikipedia API, because commons.wikimedia.org resets connections from spark). 43 clips, 35 sounds. Licence per file box: CC BY-SA 3.0, one file public domain. Several files hold the same sound twice with a pause; each take is kept separately. Speakers: 4 named uploaders (spk_w001 to w004) plus spk_w005 for files with no machine-readable uploader (could be several people).
5. **Newcastle University IPA Online**. Vowels held in isolation by a male (spk_n001) and a female (spk_n002) phonetician, British. The site ships them as mp4 video, so the audio track was extracted. 18 clips, 13 sounds. CC BY-NC 2.0 UK ("may not use for commercial purposes"). Consonants there are in a-C-a frames, so they were skipped. 7 vowel files had several unlike segments (speaker talking or repeating) and were rejected as ambiguous; one video (male /ʊ/) returns 404.
6. **GitHub bblodget/Letter_Sounds** (26 ogg letter sounds, repo GPL-3.0, sound licence not stated) and 7. **GitHub Viral169/SoundScript-Alphabet-Sound-Kit** (26 mp3, no licence). 19 and 25 clips. Origin unknown: they may be synthetic voices. Treat as the weakest sources. Mapping used letter sounds (short vowels, c skipped).

## Skipped sources and why (full list with URLs in `sources.csv`)

- **Seeing Speech**: terms forbid AI training. Skipped as instructed.
- **Kumon phonics mp3s, EnglishClub chart, Open University "Teaching with Phonics"**: the sites answer automated requests with 403 or a bot challenge (and the OU audio is all rights reserved). Skipped, not worked around.
- **British Council / TeachingEnglish and Macmillan (Underhill) charts**: only Flash, EXE or app delivery, no audio files; app extraction is not allowed. BBC Learning English: no audio file URLs found.
- **ipachart.com and the GitHub repo joshstephenson/PhoneticFlashCards**: copies of the Wikimedia clips (ipachart credits UCLA archive clips too, which are non-commercial). Duplicates, skipped.
- **Kaggle "Chaski Phoneme Project"** (CC BY 4.0, about 1,900 crowd recordings of IPA phonemes): the Kaggle list API works without login, but the file download needs a login. Skipped. Also volunteer recordings where children are not excluded.
- **Oxford Owl phonics videos**: video only, with a child voice. **OpenGameArt A-Z male voice**: letter names. **archive.org phonics lessons**: spoken lessons with words, no licence. **Freesound, Zenodo, Hugging Face, Mendeley**: searched; nothing that is isolated English phonics sounds (Freesound API needs a key). **PolyU CILL page**: example words by text-to-speech.

## Openly licensed versus research-only

- Could later move to a clean tier (with attribution, and share-alike for the model question still open): the **43 Wikimedia clips**, CC BY-SA 3.0 (35 sounds). Check each file's licence box again before any move; one is public domain.
- Open but non-commercial: Newcastle, 18 clips (CC BY-NC).
- Everything else (Read Naturally, PolyU, jbdowse, both GitHub sets) is research-only: rights reserved or no licence stated. "None stated" is not permission.

## Sounds still thin

Only 2 clips (PolyU and Read Naturally, nobody else): long-a, long-i, long-o, oi-oy, ow-ou, r-ear, r-air, r-ure. Diphthongs and r-vowels are the gap; no open source has them. extra-qu and extra-x have 3 (Read Naturally plus the two GitHub sets). Few distinct voices for any sound: at most 7 clips, mostly one voice per source.

## Quality checks

`eval/gates.py` (v0) ran on every clip, plus Whisper base.en (faster-whisper) for letter names and words. Gate failures are kept as flags in `manifest.jsonl` (the length gate fails on 149 of 227 clips; its bands are guesses made for the teacher recordings). 11 clips have no flag at all. Reject list (`rejects.jsonl`): 21 rows, all for mapping or cutting reasons (several unlike segments, no matching sound id, one decode failure). The Whisper hard-reject rule (example word leaked, or an unambiguous letter name like "bee") fired on nothing.

## Honest limits

- Nobody has listened. The sample page `sample/index.html` (92 clips, up to 2 per sound from Read Naturally, PolyU and Wikimedia) is for the owner to do that.
- Whisper base.en is a weak judge for held sounds: it hears "thank you", "yeah", "ugh" in noise, and 28 clips got no text at all. Those are soft flags, not rejections.
- `praat-parselmouth` has no wheel for spark (aarch64), so voicing and HNR gates use a small autocorrelation stand-in (`scripts/parselmouth.py`). Its numbers approximate Praat's; they are not the same as the other agents' gate runs.
- Site labels may follow a different phoneme set. PolyU and Wikimedia/jbdowse/Newcastle label UK IPA (one /ɔː/ for both aw-au and r-or; Wikimedia and Newcastle vowels are cardinal-vowel qualities, not always the English vowel; Wikimedia /u/, /i/ are the closed cardinal vowels). Read Naturally follows a US phonics set. Mappings are mine and unchecked by a phonetician.
- Stops and consonants taken from IPA charts may carry a short vowel or a released burst the phonics teacher would not say. The gates flag some of it; many are not caught.
- Speaker counts are labels, not proof: single-voice sources are assumed, spk_w005 may be several people. Adult voices were assumed from the source descriptions; no source states ages.
- Order of work: the `sources.csv` rows were written in one batch right after the first downloads (Wikimedia, Read Naturally, the two GitHub sets), not before each one.
- Uploader names for the Wikimedia files are kept only in `wm_files.json` on spark, not in the repo copy.

## Files

On spark: `clips/`, `manifest.jsonl`, `rejects.jsonl`, `stats.json`, `coverage.csv`, `sources.csv`, `scripts/` (download, cut, gates, stats), `raw/` (original downloads, 11 MB).
Local copy (text only): `manifest.jsonl`, `rejects.jsonl`, `stats.json`, `coverage.csv`, `sources.csv`, `sample_list.json`, `scripts/`, `sample/` (git-ignored with `clips/`).

---

# Round 2 (owner asleep; internal research tier, on spark only)

Goal: more real speakers, each with a full or near-full set, plus the 8 thin sounds and US accents. About 30 web searches/fetches used of the ~50 budget. New clips are in `clips2/spk_w1xx/` on spark; rows in `manifest.jsonl` carry `"round": 2` and `"open_licence"`. Sources.csv has a `round` column; each round 2 row was written before that source was downloaded.

## Sources kept (6) and new speakers (6, labels spk_w101 to spk_w106)

| Source | Speaker | Accent | Clips | Sounds covered | Terms as stated |
|---|---|---|---|---|---|
| Oxford Owl Phonics "Sounds (phonemes)" page (one mp3 per phoneme) | spk_w106 | UK | 47 | 47 of 47 | none stated; (c) Oxford University Press; robots allows |
| GitHub Masoud-EAL/LearntoRead (IPA phoneme wavs) | spk_w103 | British | 44 | 44 | none stated (GitHub "Other") |
| GitHub Tabishsohail/buzzphonics (phase 2/3/5 m4a) | spk_w101 | UK | 55 | 43 | repo MIT; audio terms not separately stated |
| GitHub yougotwill/phonics-esl (sound, repeats, word) | spk_w102 | not stated | 209 (about 5 takes per sound) | 41 | none stated |
| GitHub OddbeakerLLC/phonics-speed-challenge | spk_w104 | not stated | 25 | 24 | repo GPL-2.0; audio terms not separately stated |
| GitHub joy48poop/letter-sounds | spk_w105 | not stated | 14 | 13 | none stated |

**New clips: 394** (the 209 from phonics-esl are repeat takes of one speaker, so about 41 distinct sounds). Round 2 clips cover all 47 sound ids. 49 clips had no automatic flag; most have at least one soft gate or Whisper flag (the v0 gates are guesses, see Round 1 limits). 65 items were rejected (50 not in our 47 ids, 14 multi-segment, 1 letter name); see `rejects.jsonl`.

## The 8 thin sounds (new clips by speaker)

| Sound | w101 | w102 | w103 | w106 | new total | was |
|---|---|---|---|---|---|---|
| long-a | 3 | 5 | 1 | 1 | 10 | 2 |
| long-i | 3 | 5 | 1 | 1 | 10 | 2 |
| long-o | 3 | 5 | 1 | 1 | 10 | 2 |
| oi-oy | 2 | 5 | 1 | 1 | 9 | 2 |
| ow-ou | 2 | 5 | 1 | 1 | 9 | 2 |
| r-ear | 1 | 0 | 1 | 1 | 3 | 2 |
| r-air | 1 | 0 | 0 | 1 | 2 | 2 |
| r-ure | 1 | 0 | 0 | 1 | 2 | 2 |

Real new speakers per thin sound: long-a/i/o, oi, ow now have 4 new voices (w102 only gives repeats of one voice). The three r-vowels (ear, air, ure) only have 2 to 3 new voices: still the thinnest.

## Licensing

Openly licensed share of round 2: **0 of 394**. Two repos carry MIT or GPL-2.0 for the code, but nothing says the audio is under it, so all round 2 clips are research-only. Overall (round 1 + 2): 43 CC BY-SA 3.0 and 18 CC BY-NC of 621 clips, about 10% open.

## Skipped in round 2 (reason)

toipa.org (robots Content-Signal `ai-train=no`); AMEP letter sounds (login, CC BY-ND); Western Cape Education eresource, phonicsinternational.com, curriculumassociates.com (403 bot block); Jolly Learning and Old Dalby school (video/song only); VoxForge, UCLA SPAPL, MIT OCW (words or CV syllables, not isolated sounds); Kaggle Chaski (login to download); several GitHub apps that use TTS voices (onatm/phonicorn, mzgh330/phonics-audio) or copy the Wikimedia files, or had no audio.

## Honest limits for round 2

- Nobody has listened to round 2. The sample page has a "Round 2" heading with 94 clips (up to 2 per sound, Oxford Owl, LearntoRead, buzzphonics).
- No US-accent speaker found. UK or British: w101, w103, w106. w102, w104, w105 accents are not stated (listen before relying on them).
- GitHub sets have unknown origin: some may be synthetic or text-to-speech. I could not tell. Check by ear before use.
- LearntoRead uses IPA labels (no eə, ʊə, ə files), so r-air and r-ure have no w103 clip.
- phonics-esl (w102) was cut by position (example word dropped); a few cuts may be off.
- Process slip: during downloads two `gh_dl` chains ran at the same time for a short while, so for that period it was not strictly one request at a time (different hosts' files, still 2 s pauses per chain).
- Downloads are to spark `raw2/`; GitHub source URLs include repo owner handles (public repo names) as provenance; no real names were written by me.
- The v0 gates and Whisper flags are soft information only (80-100% of clips carry some flag).

## Files (round 2)

Spark: `clips2/`, `raw2/`, `manifest.jsonl` (621 rows, 394 round 2), `rejects.jsonl` (86), `sources.csv` (35 rows), `proc2a.log`, `proc2b.log`. Local text copy updated (`manifest.jsonl`, `rejects.jsonl`, `sources.csv`, `scripts/` refreshed with `run_round2.py`, `gh_dl.py`, `oo_dl.py`, `addsrc.py`, `process.py`); `sample/` and `clips2/` are git-ignored. Nothing committed.

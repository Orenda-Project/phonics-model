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

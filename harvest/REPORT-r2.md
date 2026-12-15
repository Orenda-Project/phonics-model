# YouTube harvest, round 2 (2026-12-15)

**All labels here are made by machines (captions, speech recogniser, on-screen letters, chart order, the v6 listener). None has been checked by Kamal's ear. Treat every clip as unverified until the ear page below has been reviewed.**

Raw audio, video and captions stay on spark (`~/kamal/phonics-model/harvest/r2/`). This repo holds only ids, timestamps and labels. Nothing was uploaded anywhere.

## 1. Why round 1 got 78 clips from 4,449 candidates

Round 1 files: `s4_segment.py`, `s6_label.py`, `s7_write.py`, `selfcheck.txt`, `rejects.jsonl`. Counts below come from those files on spark.

1. 115 sources listed, only 80 downloaded (35 never fetched). Of the 80, 22 had no plan file and were never labelled, 7 more produced no candidate. 51 videos produced candidates.
2. `s4_segment.py` cut every burst of speech: 18,011 segments. 3,073 were under 0.12 s and 2,135 over 2.0 s and were dropped; gap and length filters then left 4,527 candidates. There was no test for "is this an isolated sound", so most candidates were the teacher's carrier speech ("let's get started", "your turn", "the sound", "well done").
3. `s6_label.py` gave the position or title label to every candidate (cue O), so one cue was attached to carrier speech too.
4. 3,231 candidates (71%) were rejected because Whisper heard a dictionary word or letter name in them. 2,410 of those were 0.5 s or longer (speech, not sounds). 2,702 of them already carried a position label.
5. 925 (20%) stayed in the `check` pile with a single cue: position only 618, position plus next word 186, position plus recogniser 112. 150 had no label, 10 were overruled by OCR.
6. Acceptance needed the espeak wav2vec2 phone string (cue P), a model that research/08 shows is useless on isolated sounds, so true sounds failed it too: 211 accepted at label stage.
7. The clip-stage re-check removed 133 more (Whisper word 90, phone conflict 37, other 6): 78 kept, 19 of 47 sounds, 3 speakers.
8. OCR (cue S) ran on only 2 videos because only 2 videos had frames downloaded (`video/`): no real use.
9. No captions or chapters were fetched for the 115 sources. Chapters existed only where the old plans typed them by hand.
10. So the loss was in labelling and in not separating isolated sounds from speech, not in a lack of material: 1.2 GB of audio was already on disk.

## 2. Method (round 2)

Scripts, all `r2_*`: `r2_queries.py` (337 queries) -> `r2_search.py` -> `r2_fetch.py` (pick / one) -> `r2_cand.py` (cues + v6) -> `r2_ocr.py` (cue S) -> `r2_select.py` (decide, cut, loudness) -> `r2_stats.py` -> `r2_page.py` (ear page).

- Finer energy segmentation (50 ms bridge instead of 120 ms), 0.08 to 1.6 s, gaps of 0.12 s or more each side.
- A segment that Whisper (small.en, word times) reads as a real word (three or more phones, or consonant plus vowel, probability 0.6 or more) is not an isolated sound: dropped as a word or glued example word.
- Cues, each counted once however many tools see it: **C** chapter, description timestamp, video title (or the typed round-1 plan); **E** the example word spoken as its own short item right next to the sound, first sound by CMUdict (ng, zh, x anywhere), Whisper and captions as one cue; **L** the sound written as letters (s, sss, sh, ee, ow, ar); letter names are not a cue but a reject flag; **O** round-1 chart order; **S** bare letters on screen by OCR.
- **Keep only when two or more different cue types name the same sound** and more cues agree than disagree.
- v6 listener is a filter, never a label: reject when p(not a clean sound) is 0.5 or more, or when the verifier p(correct | sound) is under 0.30. Grade A = verifier at or above 0.698 (its 10% false-accept point); grade B = 0.30 to 0.698, kept but flagged. The big v8 teacher was not used: its checkpoint needs the training harness and a GPU someone else was training on; v6 (AUC 0.83 against Kamal's ear) was the scorer.
- Quality: reject under 80 ms, clipping, noise (segment under 15 dB above the gap noise or under 20 dB above floor), music or second voice or glued word (v6 not-clean, Whisper word), letter name (Whisper or caption token). Loudness copies at -18 LUFS (BS.1770, peak held under -1 dBFS); originals kept. A video whose median pitch is over 300 Hz is flagged `child`: none was.
- Sources dropped by title: silent-letter lessons, word families, spelling, songs and chants, titles naming another language. At most 8 clips per sound per video.
- Speaker id = channel (one id per channel; a channel with several presenters counts as one). Accent from title, description and tags (`unk` when not stated).
- Search: 594 query-by-tier searches (CC filter and plain), 2,579 distinct videos found (`r2_search_hits.jsonl`). Fetched with one yt-dlp stream, 4 s sleeps, no login, no cookies. A refusal or sign-in wall was skipped, never retried in a loop.
- Tiers kept apart in `tier`. `cc` needs the metadata licence field to read Creative Commons. A CC-labelled video from a publisher programme (Jolly Phonics, UFLI, Jack Hartmann, Groovy Phonics, Oxford and similar, matched on title or channel) was moved to `research` with a `tier_note`.

## 3. Counts

From the 80 round-1 videos (1.2 GB on disk): **284 clips** (round 1 had 78). Of them 155 overlap an old candidate; 22 of the 78 old accepted clips survive the new rules (the rest were position labels with no second cue). From 96 new downloads (74 CC-labelled, 22 research): **70 clips**.

Total **354 adult clips**, 164 grade A, 190 grade B, 42 of 47 sounds with at least one clip, 33 speaker ids. One speaker id (`spk_h004`, round 1) holds 184 of the 354 clips: speaker variety is thin.
**`cc` tier: 65 clips from 24 videos and 19 speaker ids, covering 16 of 47 sounds, 21 of them grade A.** No vowel is covered in the CC tier: the CC clips are consonants and digraphs. 5 more clips come from CC-labelled publisher videos and sit in `research`.

One-cue pool (not counted above): 234 more candidates have exactly one cue and a v6 verifier at 0.698 or more (200 research, 34 cc): `r2_pool_one_cue.jsonl`. They are not kept; an ear check of a sample would show whether the one-cue rule is too strict.

Reject counts of the final run (candidate segments): {"no_cue": 1611, "one_cue": 5147, "word_or_example_word": 7989, "v6_contradicts": 428, "kept": 412, "v6_not_a_clean_sound": 82, "source_excluded_title(silent letters, word families, songs, other languages)": 17, "noisy_or_music": 26, "letter_name": 31, "cue_conflict": 7, "per_video_cap": 55, "clipped": 3, "pool_one_cue_strong_v6_not_kept": 234}

**Goal 20 clips from 8 speakers per sound: reached for 0 of 47 sounds.** Clip count alone reaches 20 for sh (22 clips, 5 speakers), m (21, 5), n (26, 6) and ng (24, 5); s has 19 clips from 9 speakers. Of the 18 weak sounds 0 reach the goal; qu has no clip at all. Five sounds have no clip in either tier: qu, short-a, r-or, r-ear, r-ure. The `kept` figure in the reject counts (412) is before the per-video cap (55) and the clipping check (3), which leaves the 354 in the manifest.

### Weak sounds (the 18 marked wrong by ear)

| weak sound | clips cc | clips research | clips both | speakers both | grade A | 20 clips and 8 speakers |
|---|---|---|---|---|---|---|
| cons-f | 4 | 8 | 12 | 7 | 6 | no |
| cons-s | 8 | 11 | 19 | 9 | 6 | no |
| digraph-sh | 3 | 19 | 22 | 5 | 21 | no |
| digraph-th-quiet | 1 | 13 | 14 | 4 | 9 | no |
| digraph-th-voiced | 0 | 2 | 2 | 2 | 0 | no |
| cons-v | 6 | 1 | 7 | 3 | 2 | no |
| cons-z | 8 | 4 | 12 | 6 | 5 | no |
| digraph-zh | 0 | 2 | 2 | 2 | 1 | no |
| cons-h | 1 | 2 | 3 | 3 | 1 | no |
| stop-p | 4 | 5 | 9 | 5 | 2 | no |
| stop-ck | 0 | 9 | 9 | 1 | 5 | no |
| stop-g | 3 | 9 | 12 | 3 | 5 | no |
| cons-w | 4 | 14 | 18 | 2 | 10 | no |
| cons-l | 2 | 1 | 3 | 2 | 0 | no |
| cons-r | 0 | 17 | 17 | 3 | 12 | no |
| digraph-ng | 6 | 18 | 24 | 5 | 7 | no |
| extra-qu | 0 | 0 | 0 | 0 | 0 | no |
| r-air | 0 | 12 | 12 | 2 | 3 | no |

### All 47 sounds, adult clips, by tier

| sound | weak | cc clips | cc spk | research clips | research spk | both: clips | both: speakers | grade A | 20+ clips and 8+ speakers |
|---|---|---|---|---|---|---|---|---|---|
| stop-p | yes | 4 | 2 | 5 | 3 | 9 | 5 | 2 |  |
| stop-b |  | 1 | 1 | 1 | 1 | 2 | 2 | 0 |  |
| stop-t |  | 1 | 1 | 10 | 3 | 11 | 4 | 5 |  |
| stop-d |  | 0 | 0 | 2 | 2 | 2 | 2 | 0 |  |
| stop-ck | yes | 0 | 0 | 9 | 1 | 9 | 1 | 5 |  |
| stop-g | yes | 3 | 1 | 9 | 2 | 12 | 3 | 5 |  |
| stop-j |  | 0 | 0 | 2 | 2 | 2 | 2 | 1 |  |
| digraph-ch |  | 0 | 0 | 18 | 4 | 18 | 4 | 8 |  |
| cons-w | yes | 4 | 1 | 14 | 1 | 18 | 2 | 10 |  |
| cons-y |  | 0 | 0 | 9 | 2 | 9 | 2 | 8 |  |
| extra-qu | yes | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |
| extra-x |  | 0 | 0 | 3 | 3 | 3 | 3 | 1 |  |
| cons-f | yes | 4 | 3 | 8 | 4 | 12 | 7 | 6 |  |
| cons-s | yes | 8 | 5 | 11 | 4 | 19 | 9 | 6 |  |
| digraph-sh | yes | 3 | 1 | 19 | 4 | 22 | 5 | 21 |  |
| digraph-th-quiet | yes | 1 | 1 | 13 | 3 | 14 | 4 | 9 |  |
| cons-v | yes | 6 | 2 | 1 | 1 | 7 | 3 | 2 |  |
| cons-z | yes | 8 | 3 | 4 | 3 | 12 | 6 | 5 |  |
| digraph-th-voiced | yes | 0 | 0 | 2 | 2 | 2 | 2 | 0 |  |
| digraph-zh | yes | 0 | 0 | 2 | 2 | 2 | 2 | 1 |  |
| cons-h | yes | 1 | 1 | 2 | 2 | 3 | 3 | 1 |  |
| cons-m |  | 10 | 3 | 11 | 2 | 21 | 5 | 9 |  |
| cons-n |  | 3 | 2 | 23 | 4 | 26 | 6 | 3 |  |
| digraph-ng | yes | 6 | 1 | 18 | 4 | 24 | 5 | 7 |  |
| cons-l | yes | 2 | 1 | 1 | 1 | 3 | 2 | 0 |  |
| cons-r | yes | 0 | 0 | 17 | 3 | 17 | 3 | 12 |  |
| short-a |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |
| short-e |  | 0 | 0 | 14 | 2 | 14 | 2 | 10 |  |
| short-i |  | 0 | 0 | 1 | 1 | 1 | 1 | 0 |  |
| short-o |  | 0 | 0 | 3 | 2 | 3 | 2 | 0 |  |
| short-u |  | 0 | 0 | 2 | 2 | 2 | 2 | 0 |  |
| short-oo |  | 0 | 0 | 1 | 1 | 1 | 1 | 0 |  |
| long-a |  | 0 | 0 | 2 | 1 | 2 | 1 | 2 |  |
| long-e |  | 0 | 0 | 13 | 3 | 13 | 3 | 7 |  |
| long-i |  | 0 | 0 | 1 | 1 | 1 | 1 | 1 |  |
| long-o |  | 0 | 0 | 3 | 2 | 3 | 2 | 0 |  |
| long-oo |  | 0 | 0 | 4 | 2 | 4 | 2 | 2 |  |
| aw-au |  | 0 | 0 | 2 | 2 | 2 | 2 | 0 |  |
| oi-oy |  | 0 | 0 | 1 | 1 | 1 | 1 | 1 |  |
| ow-ou |  | 0 | 0 | 8 | 3 | 8 | 3 | 7 |  |
| r-ar |  | 0 | 0 | 1 | 1 | 1 | 1 | 1 |  |
| r-or |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |
| r-er |  | 0 | 0 | 5 | 2 | 5 | 2 | 2 |  |
| r-ear |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |
| r-air | yes | 0 | 0 | 12 | 2 | 12 | 2 | 3 |  |
| schwa |  | 0 | 0 | 2 | 2 | 2 | 2 | 1 |  |
| r-ure |  | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  |

adult clips kept: 354 (cc 65, research 289); child-flagged: 0; sounds with at least one adult clip: 42 of 47; sounds with 20+ clips and 8+ speakers: 0 (weak: 0 of 18)
speakers (adult): 33 cc speakers: 19 sources: 77 cc sources: 24
by round: {'r1': 284, 'r2': 70} | grades: {'B': 190, 'A': 164} | cues: {'E+L': 52, 'C+L': 160, 'C+E+L': 28, 'C+E': 79, 'L+S': 10, 'L+O': 11, 'O+S': 5, 'C+S': 9}
licences: {('research', 'standard (none shown)'): 284, ('cc', 'Creative Commons Attribution license (reuse a'): 65, ('research', 'Creative Commons Attribution license (reuse a'): 5}


### Licence table

| licence field in metadata | videos fetched | tier used |
|---|---|---|
| Creative Commons Attribution license (reuse allowed) | 106 confirmed by metadata, 95 with audio | cc (74 videos, 12 of them dropped by title) or research (21 videos, publisher programme) |
| standard (none shown) | 1 new, 115 round-1 sources | research |
| sign-in or bot wall | 153 refusals or failures against 96 fetched | skipped |

Round-1 sources are all standard licence. CC BY needs attribution if a clip ever ships: the video id in the manifest recovers channel and title.

## 4. Ear sample for Kamal

One file, 0.8 MB, audio inlined, no names: `/tmp/claude-1000/s/305642130852/scratchpad/yt-harvest2/index.html` (a copy of `r2/page/index.html` on spark). 47 sounds, a known-good human reference first (same references as `page_r9b`), then up to 4 harvested clips per sound (130 clips, adults, grade A first, speakers mixed; the 18 weak sounds first). Correct, Wrong, Letter name, Noisy plus a comment, saved in the browser, "Copy review as text" at the top. Private, for review only.

## 5. What could not be done

- 20 clips from 8 speakers per sound: not reached. YouTube sign-in walls refused about 60% of fetch attempts (153 refused or failed, 96 fetched), so 96 new videos (of 400 picked) were downloaded in about 3 hours. The CC list was worked first, so only 1 new standard-licence video was fetched.
- Vowels and r-controlled sounds in the CC tier: none.
- Captions for the 115 round-1 sources were not fetched (the budget went to new videos); Whisper stood in. OCR ran on 10 chosen videos (6 others refused) plus the 2 old videos that had frames.
- Speaker ids are per channel, not per voice; no speaker-embedding check.
- The v8 teacher was not used (see above). No clip has had a human listen.

## 6. Next step

1. Kamal reviews the ear page. The Correct rate per cue pair (C+L, C+E, E+L, with S) and per grade tells which rules to keep; grade A with C+L or C+E+L should be the first to trust.
2. If precision is good: lower the keep rule for the one-cue pool when v6 is 0.9 or more, and take more videos from the same teachers (the 3 channels that gave most clips).
3. Resume the fetch for the 300 videos not yet tried, only when YouTube stops refusing: `python r2_fetch.py one` (skips what is done), then `r2_cand.py --all-new`, `r2_select.py`, `r2_stats.py`, `r2_page.py`.

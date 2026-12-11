# Round 2 dataset: unified manifest (Task A)

Built 2026-12-11. All rows are tier=research (internal only). Audio lives on spark in `~/kamal/phonics-model/round2/data/clips/` (22.05 kHz mono 16-bit) and is never in git. Rows derived from the reference course (ReadingCraft, field `restricted=readingcraft`) are internal only: no page, no git audio. **Nobody has listened to anything in this task.** The owner listened (in another session) to the Phonics Studio takes and said they are correct; that is his ear, not a check here.

Files: `manifest.jsonl` (1403 rows: real and converted), `negatives.jsonl` (358 rows), `build_log.json`, `stats_cells.csv` (every sound x kind x method x voice cell), `scripts/`. Same text files are on spark in `round2/data/`.

## 1. What is in the manifest

| kind | method | voice | clips | where it comes from |
|---|---|---|---|---|
| real | none | rd_r001 | 47 | reference course (46 sounds) |
| real | none | rd_t001 | 41 | human teacher takes (23 sounds) |
| real | none | wh_g001 | 19 | website speaker |
| real | none | wh_g002 | 25 | website speaker |
| real | none | wh_j001 | 30 | website speaker |
| real | none | wh_n001 | 6 | website speaker |
| real | none | wh_n002 | 12 | website speaker |
| real | none | wh_p001 | 45 | website speaker |
| real | none | wh_r001 | 47 | website speaker |
| real | none | wh_w001 | 8 | website speaker |
| real | none | wh_w002 | 12 | website speaker |
| real | none | wh_w003 | 1 | website speaker |
| real | none | wh_w004 | 1 | website speaker |
| real | none | wh_w005 | 21 | website speaker |
| converted | chatterbox_vc | alice | 68 | Phonics Studio build, takes the owner approved (n 351-505) |
| converted | cosyvoice_vc | alice | 68 | Phonics Studio build, takes the owner approved (n 351-505) |
| converted | cosyvoice_vc | bella | 23 | Phonics Studio build, takes the owner approved (n 351-505) |
| converted | cosyvoice_vc | emma | 23 | Phonics Studio build, takes the owner approved (n 351-505) |
| converted | cosyvoice_vc | george | 23 | Phonics Studio build, takes the owner approved (n 351-505) |
| converted | cosyvoice_vc | heart | 23 | Phonics Studio build, takes the owner approved (n 351-505) |
| converted | knnvc | alice | 68 | Phonics Studio build, takes the owner approved (n 351-505) |
| converted | knnvc | bella | 23 | Phonics Studio build, takes the owner approved (n 351-505) |
| converted | knnvc | emma | 23 | Phonics Studio build, takes the owner approved (n 351-505) |
| converted | knnvc | george | 23 | Phonics Studio build, takes the owner approved (n 351-505) |
| converted | knnvc | heart | 23 | Phonics Studio build, takes the owner approved (n 351-505) |
| converted | openvoice | alice | 68 | Phonics Studio build, takes the owner approved (n 351-505) |
| converted | openvoice | bella | 23 | Phonics Studio build, takes the owner approved (n 351-505) |
| converted | openvoice | emma | 23 | Phonics Studio build, takes the owner approved (n 351-505) |
| converted | openvoice | george | 23 | Phonics Studio build, takes the owner approved (n 351-505) |
| converted | openvoice | heart | 23 | Phonics Studio build, takes the owner approved (n 351-505) |
| converted | praat | alice | 68 | Phonics Studio build, takes the owner approved (n 351-505) |
| converted | praat | bella | 23 | Phonics Studio build, takes the owner approved (n 351-505) |
| converted | praat | emma | 23 | Phonics Studio build, takes the owner approved (n 351-505) |
| converted | praat | george | 23 | Phonics Studio build, takes the owner approved (n 351-505) |
| converted | praat | heart | 23 | Phonics Studio build, takes the owner approved (n 351-505) |
| converted | seedvc | alice | 229 | round 1 training clips (Seed-VC, cropped to source length, 24 of 268 dropped by its own filter) |
| converted | seedvc | alice | 68 | Phonics Studio build, takes the owner approved (n 351-505) |
| converted | seedvc_f0 | alice | 15 | round 1 training clips (Seed-VC, cropped to source length, 24 of 268 dropped by its own filter) |
| converted | seedvc_f0 | alice | 68 | Phonics Studio build, takes the owner approved (n 351-505) |

Totals: **315 real, 1088 converted** (844 studio takes, 244 round 1), **1403 in the manifest**, plus 358 negatives.

Converted by method: chatterbox_vc 68, cosyvoice_vc 160, knnvc 160, openvoice 160, praat 160, seedvc 297, seedvc_f0 83.  By voice: alice 720, bella 92, emma 92, george 92, heart 92.

Voice labels: alice = British woman (ElevenLabs reference), emma = British woman (Kokoro bf_emma), heart = American woman (Kokoro af_heart), bella = higher voice used as the child-friendly one (Kokoro af_bella), george = British man (Kokoro bm_george). These are adult voices; the higher voice is not a child.

Fields per row: `id, path, sid, ipa, kind, method, voice, source_clip_id, src_group, src_speaker, source_collection, accent, duration, drift, flags, n_drift_flags, tier, restricted, batch` (+ `source_owner_cut`, `source_match_ncc`, `studio_take`, `upstream_flags` where they apply). `source_clip_id` is the real clip a converted clip came from (a real clip is its own source); for 2 of the owner's teacher cuts (short-e, stop-p) the cut did not match any refdata take well, so the id is `owner_cut/<name>` and only `src_group` (speaker:sound) is reliable. `src_group` is what the split uses. Accent of a converted clip is the accent of the target voice.

Note on the source clip of a studio take: the owner cut his own source clips (`vc-phon/srcwav`, 23 teacher sounds, 45 course sounds), which differ a little from the refdata cuts. Drift is measured against his cut (the exact input of the converters); the id points to the matching refdata take.

## 2. Clips per sound

Columns: real clips from the teacher (T), reference course (C), websites (W, speakers in brackets); converted clips from the studio build by method (seed = Seed-VC, f0 = Seed-VC f0, cb = Chatterbox VC, pr = Praat, kn = kNN-VC, ov = OpenVoice, cs = CosyVoice3) and from round 1 (r1); negatives (letter name, added vowel, Jugnu, near miss).

| sound | T | C | W (spk) | seed | f0 | cb | pr | kn | ov | cs | r1 | neg: letter/vowel/jugnu/near |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stop-p | 2 | 1 | 4 (4) | 2 | 2 | 2 | 6 | 6 | 6 | 6 | 3 | 6/6/1/8 |
| stop-b | 1 | 1 | 6 (6) | 2 | 2 | 2 | 6 | 6 | 6 | 6 | 7 | 6/6/1/7 |
| stop-t | 2 | 1 | 5 (5) | 2 | 2 | 2 | 6 | 6 | 6 | 6 | 6 | 6/6/1/9 |
| stop-d | 2 | 1 | 6 (6) | 2 | 2 | 2 | 6 | 6 | 6 | 6 | 7 | 6/6/1/8 |
| stop-ck | 3 | 1 | 4 (4) | 2 | 2 | 2 | 6 | 6 | 6 | 6 | 7 | 12/6/1/9 |
| stop-g | 2 | 1 | 6 (6) | 2 | 2 | 2 | 6 | 6 | 6 | 6 | 8 | 6/6/1/8 |
| stop-j | 0 | 1 | 5 (5) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 5 | 6/6/1/0 |
| digraph-ch | 0 | 1 | 4 (3) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 0/6/0/0 |
| cons-w | 1 | 1 | 5 (4) | 2 | 2 | 2 | 6 | 6 | 6 | 6 | 6 | 6/0/1/0 |
| cons-y | 2 | 1 | 6 (6) | 2 | 2 | 2 | 6 | 6 | 6 | 6 | 8 | 6/0/1/0 |
| extra-qu | 1 | 1 | 3 (3) | 2 | 2 | 2 | 6 | 6 | 6 | 6 | 3 | 6/0/1/0 |
| extra-x | 2 | 1 | 3 (3) | 2 | 2 | 2 | 6 | 6 | 6 | 6 | 4 | 6/0/1/0 |
| cons-f | 2 | 1 | 5 (5) | 2 | 2 | 2 | 6 | 6 | 6 | 6 | 6 | 6/0/1/6 |
| cons-s | 2 | 1 | 6 (5) | 2 | 2 | 2 | 6 | 6 | 6 | 6 | 7 | 6/0/1/7 |
| digraph-sh | 0 | 1 | 5 (4) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 5 | 0/0/0/0 |
| digraph-th-quiet | 0 | 1 | 5 (4) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 3 | 0/0/0/8 |
| cons-v | 2 | 1 | 6 (6) | 2 | 2 | 2 | 6 | 6 | 6 | 6 | 5 | 6/0/0/6 |
| cons-z | 0 | 1 | 6 (6) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 5 | 6/0/0/9 |
| digraph-th-voiced | 0 | 1 | 5 (4) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 0/0/0/9 |
| digraph-zh | 0 | 1 | 4 (3) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 4 | 0/0/0/0 |
| cons-h | 2 | 1 | 5 (5) | 2 | 2 | 2 | 6 | 6 | 6 | 6 | 6 | 6/0/1/0 |
| cons-m | 2 | 1 | 5 (5) | 2 | 2 | 2 | 6 | 6 | 6 | 6 | 7 | 6/0/1/10 |
| cons-n | 2 | 1 | 7 (6) | 2 | 2 | 2 | 6 | 6 | 6 | 6 | 7 | 6/0/1/8 |
| digraph-ng | 0 | 1 | 4 (4) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 4 | 0/0/0/0 |
| cons-l | 1 | 1 | 6 (6) | 2 | 2 | 2 | 6 | 6 | 6 | 6 | 7 | 6/0/1/0 |
| cons-r | 2 | 1 | 6 (6) | 2 | 2 | 2 | 6 | 6 | 6 | 6 | 8 | 6/0/1/0 |
| short-a | 1 | 1 | 7 (7) | 2 | 2 | 2 | 6 | 6 | 6 | 6 | 8 | 6/0/1/0 |
| short-e | 1 | 1 | 7 (7) | 2 | 2 | 2 | 6 | 6 | 6 | 6 | 7 | 6/0/1/10 |
| short-i | 2 | 1 | 7 (7) | 2 | 2 | 2 | 6 | 6 | 6 | 6 | 9 | 6/0/1/9 |
| short-o | 2 | 1 | 7 (7) | 2 | 2 | 2 | 6 | 6 | 6 | 6 | 9 | 6/0/1/0 |
| short-u | 2 | 1 | 7 (7) | 2 | 2 | 2 | 6 | 6 | 6 | 6 | 9 | 6/0/1/0 |
| short-oo | 0 | 1 | 5 (5) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 5 | 0/0/0/0 |
| long-a | 0 | 1 | 2 (2) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 0/0/0/0 |
| long-e | 0 | 1 | 6 (6) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 6 | 0/0/0/0 |
| long-i | 0 | 1 | 2 (2) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 0/0/0/0 |
| long-o | 0 | 1 | 2 (2) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 0/0/0/0 |
| long-oo | 0 | 2 | 7 (6) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 8 | 0/0/0/0 |
| aw-au | 0 | 0 | 5 (5) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 4 | 0/0/0/0 |
| oi-oy | 0 | 1 | 2 (2) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 0/0/0/0 |
| ow-ou | 0 | 1 | 2 (2) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 0/0/0/0 |
| r-ar | 0 | 1 | 6 (6) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 6 | 0/0/0/0 |
| r-or | 0 | 1 | 4 (4) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 4 | 0/0/0/0 |
| r-er | 0 | 1 | 6 (6) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 6 | 0/0/0/0 |
| r-ear | 0 | 1 | 2 (2) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 0/0/0/0 |
| r-air | 0 | 1 | 2 (2) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 2 | 0/0/0/0 |
| schwa | 0 | 1 | 5 (5) | 1 | 1 | 1 | 1 | 1 | 1 | 1 | 5 | 0/0/0/0 |
| r-ure | 0 | 1 | 2 (2) | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0/0/0/0 |

Per sound x kind x method x voice: `stats_cells.csv` (long format).

## 3. Thin sounds

- **No human-teacher take (24 sounds):** stop-j, digraph-ch, digraph-sh, digraph-th-quiet, cons-z, digraph-th-voiced, digraph-zh, digraph-ng, short-oo, long-a, long-e, long-i, long-o, long-oo, aw-au, oi-oy, ow-ou, r-ar, r-or, r-er, r-ear, r-air, schwa, r-ure. Every teacher-derived converted clip (voice conversion of the teacher) exists only for the other 23 sounds.
- **Studio-converted clips exist only from the reference course (22 sounds, internal use only):** stop-j, digraph-ch, digraph-sh, digraph-th-quiet, cons-z, digraph-th-voiced, digraph-zh, digraph-ng, short-oo, long-a, long-e, long-i, long-o, long-oo, oi-oy, ow-ou, r-ar, r-or, r-er, r-ear, r-air, schwa. For these the 8 studio methods x voices come from ONE recording of ONE voice.
- **No studio-converted clip at all:** aw-au, r-ure (aw-au has no reference-course clip).
- **3 or fewer real clips in total:** long-a (3), long-i (3), long-o (3), oi-oy (3), ow-ou (3), r-ear (3), r-air (3), r-ure (3).
- **Fewest distinct real speakers (collection speaker labels):** long-a (3), long-i (3), long-o (3), oi-oy (3), ow-ou (3), r-ear (3), r-air (3), r-ure (3), digraph-ch (4), digraph-zh (4).
- Only 5 target voices and 2 families of source (teacher, course) plus 12 website speaker labels. Only adult voices. The converted "higher" voice is not a child.

## 4. Measured drift vs the source (flags, nothing deleted)

Same measures as `vcreview/scripts/vc_measure.py` (loud part = frames within 20 dB of the peak): voiced-frame fraction (Praat pitch), spectral centre of gravity (COG), share of power above 3 kHz, loud-part duration ratio, burst rise. Rules (from `vcreview/REPORT.md` section 3, item 3, and section 1.4/1.5): **lost_voicing** (v, z, zh, voiced th: converted voiced fraction under 0.5 or down by more than 0.4); **gained_hiss** (the same sounds: share above 3 kHz up by more than 0.15); **lost_hiss** (s, sh, f, quiet th, h: COG ratio under 0.5 or share above 3 kHz down by more than 0.3); **gained_voicing** (voiceless fricatives: voiced fraction up by more than 0.4); **cog_shift** (COG ratio over 1.5); **stop_longer** (stops and ch/j: loud part over 1.25 times the source); **longer** / **shorter** (any other sound: ratio over 1.25 or under 0.75); **burst_weak** (stops: source burst at least 15 dB, converted under 8 dB; the burst measure is noisy and Praat, kNN-VC and OpenVoice outputs sit near 10 to 13 dB, so the threshold is strict); **chatterbox_on_fricative** (Chatterbox VC on a voiceless fricative: known to turn s into a buzz); **click_cut** is information, not a drift flag (the first 0.13 s of Seed-VC takes was cut, 92 clips).

**203 of 1088 converted clips carry at least one drift flag** (19 percent). Many measures are noisy on 0.2 to 1 s clips, so a flag means "look or down-weight", not "wrong".

| method | clips | flagged | burst_weak | chatterbox_on_fricative | cog_shift | gained_hiss | gained_voicing | longer | lost_hiss | lost_voicing | shorter | stop_longer |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| chatterbox_vc | 68 | 18 | 3 | 8 | 0 | 0 | 1 | 1 | 2 | 0 | 6 | 4 |
| cosyvoice_vc | 160 | 42 | 0 | 0 | 0 | 0 | 9 | 12 | 15 | 0 | 13 | 6 |
| knnvc | 160 | 36 | 10 | 0 | 8 | 0 | 0 | 1 | 0 | 1 | 21 | 0 |
| openvoice | 160 | 69 | 13 | 0 | 3 | 0 | 4 | 31 | 6 | 0 | 2 | 17 |
| praat | 160 | 8 | 8 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| seedvc | 297 | 18 | 0 | 0 | 4 | 3 | 0 | 4 | 0 | 1 | 2 | 5 |
| seedvc_f0 | 83 | 12 | 0 | 0 | 3 | 1 | 0 | 1 | 2 | 0 | 3 | 3 |

By batch: studio 192 of 844, round1 11 of 244.

Voiced and voiceless fricatives (the sounds the rules were made for): flagged / total converted clips per sound

| sound | clips | flagged | flags seen |
|---|---|---|---|
| cons-v | 35 | 11 | lost_voicing 2, gained_hiss 2, cog_shift 5, shorter 2, longer 1 |
| cons-z | 12 | 1 | cog_shift 1 |
| digraph-zh | 11 | 2 | gained_hiss 1, shorter 1 |
| digraph-th-voiced | 8 | 4 | gained_hiss 1, cog_shift 3 |
| cons-s | 37 | 14 | lost_hiss 10, gained_voicing 5, chatterbox_on_fricative 2, shorter 6, longer 1, cog_shift 1 |
| digraph-sh | 12 | 2 | chatterbox_on_fricative 1, cog_shift 1 |
| cons-f | 36 | 19 | chatterbox_on_fricative 2, lost_hiss 11, shorter 10, cog_shift 2, longer 1 |
| digraph-th-quiet | 10 | 1 | shorter 1, chatterbox_on_fricative 1 |
| cons-h | 36 | 17 | chatterbox_on_fricative 2, cog_shift 5, gained_voicing 9, longer 5, lost_hiss 4 |

Stops and ch/j: 35 of 240 converted clips have a loud part over 1.25 times the source.

## 5. Negatives list (for the listener)

`negatives.jsonl`: each row has `intended_sid` (the sound the listener is told was asked), `neg_type`, `why`, and for near-miss `true_sid` and `source_clip_id`.

| type | rows | how made | why wrong |
|---|---|---|---|
| jugnu_known_wrong | 23 | the 23 Jugnu TTS letter sounds | by our reading 17 of 23 have a schwa tail or are too long; the set is called wrong, not every clip |
| letter_name | 156 | untuned Piper (en_GB alba medium, `.venv-piper`) says the letter NAME as a word ("bee", "eff", "ay"), 26 letters x 6 voice-setting variants | letter name instead of the sound; for a, e, i, o, u the name is the long vowel, wrong for the short sound |
| added_vowel | 48 | untuned Piper says "buh puh tuh duh kuh guh juh chuh" as text, 6 variants each | stop with a vowel added |
| near_miss | 131 | a real clip of X presented as intended Y for f/th, v/voiced th, s/z, m/n, short e/short i, b/p, d/t, g/k (both directions) | it is a different sound |

The Piper clips were made by text, not checked by ear: espeak may read "ay", "el" or "you" in an unexpected way. Splits of the negatives are by intended sound (see `listener/splits.json`): about half of the sounds are held out as T3.

## 6. Split summary (`listener/splits.json`)

| role | meaning | real | converted |
|---|---|---|---|
| train | used for training and cross-validation | 202 | 909 |
| T1 | real clips of 3 held-out website speakers | 102 | 0 |
| excl_T1src | converted from the T1 speakers' clips: never trained on | 0 | 54 |
| T2 | real teacher takes of 5 sounds (stop-d, cons-f, cons-m, short-i, stop-ck) | 11 | 0 |
| T2conv | everything converted from those takes | 0 | 125 |

Negatives: T3 168, calib 77, train 73, val 40 (T3 = held-out half, calib = near-miss from training speakers used only to set thresholds, val = validation negatives).

## 7. Limits (all of them)

- Nobody listened to any clip in this task. The owner's approval of the studio takes is the only ear that has heard them; I did not check it.
- Only adult voices. The "higher" converted voice (af_bella) is not a child; converted voices are not children. No real child recording exists in this set.
- Converted clips copy the source's timing and pronunciation: they add voice variety and no pronunciation variety. There are 2 real source families (teacher, reference course) behind all studio takes.
- The reference course clips and everything derived from them are internal only; the course mapping `u-long` to long-oo is unverified.
- Website labels follow different phoneme sets (see `webharvest/REPORT.md`); the owner listened to a 92-clip sample of them and approved, not to all 227.
- Drift flags rest on noisy measures at 0.2 to 1 s; some flags are fair clips, some bad clips carry none. Round 1 clips were already filtered by round 1's own drift rule, so they are flagged less often.
- FreeVC, RVC and Vevo takes exist on spark (`vc-zoo/out`) but are not in the Phonics Studio build and were not included.
- Speaker labels are labels: the website sources assume one voice per source; `wh_w005` may be several people. The `wh_r001` label is Read Naturally (round 1's own label), different from `rd_r001` (reference course).

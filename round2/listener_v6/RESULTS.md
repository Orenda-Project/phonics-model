# Listener v6 results (2026-12-12)

**Nobody has listened to any of this. Every number below is a machine score and only a progress meter.**
The listener hears one isolated sound and says correct / not sure / wrong for the sound it was asked about.

## Short answer

- Target (at least 80% of correct clips accepted, at most 10% of wrong clips accepted, letter names rejected at least 85%): **NOT met.**
  Best big model: 67% of correct clips accepted on the cleaned test (95% range 57-77), 4-5% wrong accepted on the test negatives, 94% of letter names rejected.
  Only the letter-name part of the target is met.
- It is **not safe to tell a child "wrong"**. About a third of correct clips are not accepted, there is no real isolated-sound test from children's microphones, and no consonants from children at all.
  "Not sure" is the only honest answer when it does not accept. On the owner's ear review it accepted 0 of the 35 clips he marked wrong (good), but also only 63% of the 27 he marked correct (small sample).
- The old plateau (about 51% top-1 on unseen speakers) was a data problem only in part. More voices lifted the clean-voice test and the vowel test a lot, and a per-sound verifier lifted accept-correct at the same wrong-accept rate. Two data tries then gave no gain beyond noise (about 10 points) on the cleaned test, so I stopped.
- The tiny students (1 MB, 3 MB) are **worse** than v5 tiny 3 MB on the cleaned test and are not recommended. They were trained for only 3500 steps (v5 used 8000) because the GPU was shared, and distilled from the earlier teacher (c3), not the chosen one.

## What was fixed in the test set

- Speaker-disjoint split, asserted in code (no speaker in two splits). The v4 validation-speaker leak is gone.
- jbdowse (UK) labels mapped to the 47 ids through `inventory/en.tsv` (UK IPA). The UK "aw" clip is the same audio as "or", so it counts as correct for either id (30 rows became 29).
- SoundScript (25 clips) says letter names, so it is now a **negative-only** set, not a positive.
- Cleaned test T1c = Read Naturally (US, 47 clips) + jbdowse (UK, 29 clips) = **76 clips, 2 speakers**. Range on 76 clips is about plus or minus 10 points.
- The old 102-row T1 was rebuilt and matches the documented v4 number (51 / 75), so the handling is right.
- Thresholds come from validation data only. Wrong-accept is measured on test negatives (letter names, sound plus added vowel, neighbour sound, noise/artefacts).

## Before and after on the cleaned test (top-1 / top-3 / correct accepted at 10% and 5% wrong accepted)

| listener | T1c top-1 | top-3 | accept correct @10 | @5 | wrong accepted @10 (avg of 4 negative types) | letter names rejected @10 |
|---|---|---|---|---|---|---|
| v4 big | 64 | 89 | 34 | 18 | 6 | 97 |
| v5 big (armD) | 59 | 87 | 54 | 34 | 16 | 94 |
| v4 tiny 1 MB | 42 | 76 | 49 | 34 | 11 | 92 |
| v5 tiny 3 MB | 51 | 80 | 58 | 41 | 16 | 94 |
| v6 c3 big + verifier (alt, no Chaski) | 68 | 89 | 72 (63-82) | 58 | 6 | 94 |
| **v6 c5 big + verifier (chosen, with Chaski)** | 66 | 87 | **67 (57-77)** | 57 | **5** (4 @5) | 94 |
| v6 tiny 1 MB | 37 | 62 | 39 | 24 | 14 | 94 |
| v6 tiny 3 MB | 39 | 75 | 50 | 20 | 13 | 95 |

Chosen model: c5 (stage 2 on the old real clips + Hillenbrand + round 2 and 3 web arms + Chaski, then a per-sound verifier). c3 (same without Chaski) scores 72 vs 67 on T1c, which is inside the noise, and 78 vs 63 on the owner's ear sample (27 clips, also noise). c5 was chosen because it is far better on crowd recordings (below), has the lowest wrong-accept, and was trained on more voices. If you only care about clean studio voices, c3 is as good; both are kept (`listener_v6_c3.pt` on spark).

By source for c5 verifier: US studio voice 79% accepted (top-1 79), UK voice 48% (top-1 45). UK is the weak spot. Tolerant UK marking adds only 3-7 points.

## Held-out groups

| group (all speakers never seen in training) | n | v4 big top-1 / accept@10 | v5 big | v6 c3 + verifier | v6 c5 + verifier |
|---|---|---|---|---|---|
| Hillenbrand children (vowels only, in-domain) | 120 | 50 / 9 | 45 / 31 | 98 / 98 | 97 / 98 |
| Hillenbrand adults (vowels only) | 228 | 49 / 9 | 47 / 38 | 96 / 98 | 96 / 96 |
| **Chaski held-out speakers (12 consonants, crowd phones)** | 147 | 81 / 39 | 27 / 18 | 65 / 8 | **95 / 43** |
| Child phones cut from words (speechocean762, not isolated) | 4854 | 51 / 8 | 48 / 28 | 50 / 18 | 50 / 12 |

- Hillenbrand is in-domain (same recording setup as the training speakers), so it does not tell you how a child on a tablet will do. It only shows that voices of boys and girls can be learned. Do not read it as "children are solved".
- Chaski held-out: 11 speakers, 147 clips, fully unseen. Crowd phones are noisy, so strict thresholds from clean validation data accept only 43% even though top-1 is 95%. Without Chaski in training (c3) the same test gets 65% top-1 and only 8% accepted. So Chaski helps a lot on crowd-style audio. The 95% is on the same kind of audio the model trained on, not proof for other microphones.
- 21 of the 147 Chaski test clips fail a simple check (long active part, clipping, noise floor) and may be words or carrier-vowel takes. Flags are in `chaski_flags.json`. I did not hand-listen to any of them.

## Letter names, noise and other negatives (v6 c5 verifier, accepted wrongly @10, test set)

| negative | accepted wrongly |
|---|---|
| letter names (SoundScript real, 25) | 12% |
| letter names (TTS, 84) | 5% |
| all letter names | **6% (94% rejected; target 85% met)** |
| sound plus added vowel | 0% |
| neighbour sound (m/n, e/i, b/p, d/g, k/t, ch/sh ...) | 2% |
| artefacts: clipping, hum, noise, buzz, low bit rate, dropout, reverb, cut-off | 10% (clipping and low bit rate worst) |
| Jugnu clips known to be wrong (12, labels noisy) | 25% |

The artefact and added-vowel types are the same families used in training, applied to unseen test clips, so the real figure on new kinds of bad audio will be worse. The "not a clean sound" output flags only about one in five artefacts. It never flags clean test clips.

## Owner's ear review as a test (188 clips from round 4; 27 correct, 126 close, 35 wrong; never trained on)

| listener | accepts "correct" | accepts "close" | accepts "wrong" @10 / @5 | wrong accepted on his 12 hard sounds @10 | AUC correct vs wrong |
|---|---|---|---|---|---|
| v4 big | 70 | 23 | 3 / 0 | 3 | 0.91 |
| v5 big | 74 | 53 | 11 / 3 | 10 | 0.92 |
| v6 c3 classifier | 63 | 19 | 0 / 0 | 0 | 0.89 |
| v6 c5 classifier | 33 | 8 | 3 / 0 | 3 | 0.92 |
| v6 c3 verifier | 78 | 25 | 0 / 0 | 0 | 0.92 |
| **v6 c5 verifier (chosen)** | 63 | 25 | **0 / 0** | 0 | 0.90 |
| v4 tiny | 78 | 50 | 9 / 3 | 6 | 0.92 |
| v5 tiny 3 MB | 78 | 63 | 23 / 9 | 23 | 0.86 |
| v6 tiny 1 MB | 63 | 39 | 6 / 0 | 3 | 0.89 |
| v6 tiny 3 MB | 81 | 51 | 14 / 3 | 13 | 0.90 |

"A listener that accepts clips he marked wrong is not usable": the v6 big verifiers (c3 and c5) accept none, the v5 listeners and all tiny students do accept some. The cost is that they also accept few of the "close" clips (25%), which is the right behaviour for "close". AUC for correct-plus-close vs wrong is only 0.78-0.80 for every model, so no model reliably separates "close" from "wrong". Only 27 correct and 35 wrong clips: treat every figure as plus or minus 15.

## Sources

| source | licence | speakers | clips | use |
|---|---|---|---|---|
| Hillenbrand 1995 hVd vowels (GitHub mirror) | MIT mirror, hosted with the author's permission | 139 (men, women, boys, girls) | 1668 vowels cut from words | train 95 spk, val 15, test 29 |
| Read Naturally (US) | not stated (website audio) | 1 | 47 | **test (T1c)** |
| jbdowse (UK) | not stated (website audio) | 1 | 29 | **test (T1c)** |
| 8 small web voices (letter_sounds, newcastle, Wikimedia) | mixed, mostly CC | 8 | 79 | validation |
| ReadingCraft, human teacher, PolyU | mixed / not stated | 3 | 132 | train |
| Round 2 web voices (buzzphonics, phonics-esl, LearntoRead, speed-challenge, letter-sounds, Oxford Owl) | terms mostly unstated; not ear-approved | 6 | 392 | train, separate arm "r2" |
| Round 3 GitHub phonics repos (readquest, PhonicsPlayground, yarareads, charlottes-castle, sound-quest, PhonicsFun, ThePhonemeLab, an AU voice, one probably synthetic) | no audio licence stated (code MIT in two) ; not ear-checked | 10 voice folders | 417 | train, separate arm "r3" |
| **Chaski phoneme project (Kaggle)** | **CC BY 4.0** | 54 (43 train, 11 test) | 840 consonant clips (693 train, 147 test; 110 train clips dropped by simple checks) | train arm "chk" + **held-out test** |
| SoundScript | not stated | 1 | 25 | **negative test only** (says letter names) |
| Letter names: TTS (old), real od voice, alpha NL female | mixed | 1 + 1 + 1 | 84 test + train/val | negatives |
| speechocean762 + Common Phone (cut phones from words) | CC BY 4.0 / CC0 | many | packs from v4 | stage 1 + child-phone test |
| NNCES children (Kaggle, CC0, 6.7 GB) | CC0 | 50 children | not used | download was still running; cutting phones from words needs alignment, not done |
| English pronunciation assessment dataset (Kaggle, CC0) | CC0 | - | 0 audio | **CSV only, no audio, not used** |
| US pronunciation of English words (Kaggle) | log says apache-2.0, scraped from a dictionary site, doubtful | 1 voice | words (mp3) | not used (internal research only if ever) |
| Wikipedia IPA chart clips (HF) | CC BY-SA | 1 | 37 | not used (copies of clips already held) |

Everything with doubtful terms stays on spark, internal research only. No audio or weights are in git.

### Which of the 47 sounds Chaski covers

Covered (12): stop-b, stop-d, stop-t, stop-ck (k), cons-w, cons-y (j), cons-h, cons-l, cons-m, cons-n, cons-s, digraph-sh. About 70 clips each, 54 speakers.
Not covered (35): all vowels and vowel combinations (Chaski vowels are Spanish/Quechua a, e, i, u with no clean English match), stop-p, stop-g, stop-j, digraph-ch, th (both), ng, zh, cons-f, v, z, r, extra-qu, extra-x, schwa and the r-vowels. Chaski folders for non-English phones (nasal vowels, ɲ, ɸ, ɽ, affricate ligatures, labiovelar k) were not used.
Crowd labels are not checked by ear. I only checked by simple signal rules (21 of 147 test clips and 110 train clips flagged; the 110 train clips were left out of training). I did not use the big listener to flag clips, so a wrong label that sounds fine would still be in.

## What did and did not work

- Worked: real voices of boys and girls (Hillenbrand vowels), the per-sound verifier (accept-correct 50 to 72 at similar wrong-accept; wrong-accept roughly halved), real and TTS letter names plus noise/added-vowel negatives as training negatives, Chaski for crowd-style audio (top-1 65 to 95, accept 8 to 43 on its held-out speakers).
- No gain beyond noise on the cleaned T1c classifier: Hillenbrand (adding Hillenbrand: 58 vs 62), the round 2 and round 3 web arms (68 vs 62), Chaski (66 vs 68). Per-class thresholds (stop / continuant / vowel) changed nothing.
- Did not work: tiny students (see above); the plain classifier probability alone (needs the verifier); hum and low bit rate artefacts are still accepted too often; UK voices stay weak.
- The big gap that remains is real isolated sounds from children's microphones and from many accents. Nothing found online fills it: Chaski is adult crowd phones for 12 sounds, NNCES is children but running words.

## Files

`export/` (on the laptop: `listener_v6_tiny_1mb.onnx` 1.4 MB, `listener_v6_tiny_3mb.onnx` 3.0 MB, `thresholds.json`, `sids.json`, `example.py`, `scorer.py`, `listener_v4_features.py`, `tiny_info.json`). On spark only: `export/listener_v6.pt` (644 MB, fp16 encoder + verifier = c5, thresholds inside) and `export/listener_v6_c3.pt` (c3). Same scorer interface as v4 (`forward(wave) -> 48 log-probs`), plus `verify(wave, k)` and thresholds `t_verifier` {0.10: 0.698, 0.05: 0.793}.
Tiny CPU speed, 1 thread: 1 MB 0.96 ms, 3 MB 1.63 ms plus 0.4 ms features (parity with the PyTorch student 1e-6).
Checks run: scorer vs training code on 265 clips (top-1 agreement 98.9%, no verdict flips, gradient reaches the waveform) for the c3 package; the c5 package was built the same way and used in the ear review, not re-run through the 265-clip check. The tiny ONNX files were scored through onnxruntime on all test sets. Not verified: any real listening, any phone microphone, the 3 MB student on a device.
Also here: `preds/*.metrics.json`, `preds/ear_agreement.json`, `preds/extra6.json`, `logs/`, `scripts/`, `registry6.jsonl`, `neg6.jsonl` (owner handles removed), `chaski_flags.json`.

# Critic R1: facts check of PLAN.md and README.md against research 01-03

Date: 2026-12-11. Scope: PLAN.md (all 811 lines), README.md, research/01-data.md, 02-models.md, 03-eval-and-evidence.md. Each finding gives the plan location, what it says, and what the evidence says. Most serious first.

## Web spot-checks (run today)

| Claim | Source checked | What the page says |
|---|---|---|
| Piper code is GPL-3.0 (PLAN 6.3, 11) | https://github.com/OHF-Voice/piper1-gpl | "GPL-3.0 license" (sidebar, COPYING file). Confirmed. The page does not say it is a successor of rhasspy/piper, and says nothing about the original repo's licence. Not checked: https://github.com/rhasspy/piper licence. |
| LibriTTS-R licence (PLAN 4.3, 11) | https://www.openslr.org/141/ | "License: CC BY 4.0". Confirmed. |
| LibriTTS-R conflict (PLAN 4.3, 10 risk 9) | https://huggingface.co/datasets/mythicinfinity/libritts_r/blame/main/README.md | YAML header `license: cc-by-4.0`. BibTeX entry Koizumi2023 has `copyright = "http://creativecommons.org/licenses/by-nc-nd/4.0/"`. The conflict is real. The plan's "resolve in M0" is correct, but no research file says so; research 01 says "Probably yes". |
| VCTK CC BY 4.0 (PLAN 4.3, 11) | https://datashare.ed.ac.uk/handle/10283/3443 | Page lists version 0.92 and a `license_text.txt` file. It does not state the licence name on the page. The research's CC BY 4.0 comes from a third-party HF Space mirror (research 01 s1). **Not confirmed on the official source.** |
| Common Phone CC0 and 6 languages, 11,246 speakers (PLAN 4.3, 11) | https://zenodo.org/record/5846136 | "Creative Commons Zero v1.0 Universal"; "11.246 speakers in 6 languages". Confirmed. The language list is not shown. |
| Hi-Fi TTS CC BY 4.0 (PLAN 4.3) | not checked (fetch budget) | Not verified by me. |

Result: 4 of 5 decision-critical licences checked. Two of them (VCTK, LibriTTS-R BibTeX) show the plan's wording is right but the sourcing is weaker than the plan implies.

---

## Findings

**1. ReadingCraft use during recording and review is not what the plan says (PLAN 4.2 "Reference", 4.4, 8.2 step 3; research 03 s1.4, s1.2).**
- Plan: the speaker may hear ReadingCraft "on closed headphones before a take ... as a listening reference (internal use)". Blind A/B uses "ReadingCraft internal only". The plan's README and section 4.1 say "Copyrighted".
- Evidence: research 03 s1.4 and 01 s2 say only "Copyrighted, internal only". No research file reads ReadingCraft's terms, and no source is cited for the copyright claim. Research 03 s1.2 says the teacher's target is "ReadingCraft style and length". Imitating a copyrighted recording as a model for new recordings is a derivative-work risk. That risk would also cover the "own_recording" licence on every take recorded while listening to it.
- Dropped: the plan treats "internal" as a safe boundary. The blind review in 8.2 uses listeners who are not Kamal, so "internal" is not defined. No research file considers this.

**2. "No open dataset of isolated phonics sounds exists" is stated as fact (README headline 1; PLAN s1 "No open dataset ... exists").**
- Evidence: research 01 s2 says only "I could not find"; s7 gap 1 says "Kaggle, Hugging Face (only two keyword searches) and Zenodo were searched shallowly; a miss is possible." Kaggle was never searched (01 s2, PLAN risk 26). The plan's own risk table hedges, but the README headline and the section 1 paragraph do not.

**3. "Nobody has published / tested" claims go beyond the research (README headline 2; PLAN 6.4 "Nobody has tested them on isolated sounds"; PLAN 10 risk 1 "No source tests ...").**
- Evidence: research 02 s0 item 2 and s3 say "I found no paper or model card"; 02 s1 says "No source tests a single-phoneme input ... My search ... found nothing". That is a search result, not a claim about what has been published. Likewise 02 s2 row (b) says a kNN-VC study on non-speech found limits, so "nobody has tested VC on isolated sounds" is not what the research found.

**4. "For 44 fixed sounds in two voices, recorded clips win" (README headline 3; PLAN s1, s2 table).**
- Evidence: research 02 s0 item 1 says "For 44 fixed sounds in **one voice**, recorded clips beat any model." The two-voice extension is the plan's own and is not in any research file.

**5. Duration bands labelled "ruling" are the research's summary, and the measured references fall outside them (PLAN s3 table and notes, 8.4 rows 6-7, 6.1 defaults).**
- Plan: stops "0.4-0.5 s (ruling)"; continuants and vowels "0.65-0.8 s"; short-a in the vowel class "0.65-0.8 s".
- Evidence: research 03 s1.2 says "About 0.4-0.5 s" and "the numbers above are a summary of [the human clips and ReadingCraft]". The teacher's words were "short" and "NOT 1-1.5 s"; the numbers are not rulings. Research 03 s1.2 measured ReadingCraft p = 0.37 s and a-short = 0.50 s. Both are outside the bands the plan calls rulings. The plan's gate 1 uses 0.30-0.55 s for stops, so the gate and the "ruling" disagree.

**6. The "feather" example word is labelled as the teacher's ruling (PLAN s3 table row digraph-th-voiced, and line 108 "(ruling)").**
- Evidence: no research file mentions "feather". Grep confirmed this. Unsupported.

**7. Model-size arithmetic is internally inconsistent (PLAN 6.1 budget table).**
- Plan: acoustic model "1-8 M params, 10 MB or less at FP16", citing tiny-voca 4.5 M = 21.4 MB FP32.
- Arithmetic: 4.5 M at FP32 is about 18 MB of weights, so about 9 MB at FP16. An 8 M model at FP16 is about 16 MB. The 10 MB cap allows about 4.5-5 M parameters, not 8 M. The plan's range is wrong by its own cited number.

**8. "Under 30 MB looks realistic" and "runs as ONNX in the browser and on Android" stated as fact (README headline 7; PLAN s1).**
- Evidence: research 02 s4.3 says "Under 30 MB is realistic" as the author's own judgement (s4 is labelled "engineering judgement, not from a source"). PLAN 6.1 labels the budget "guess". PLAN 10 risk 18 says phone speed is unknown. The on-device claim is untested.

**9. HiFi-GAN's cost is omitted from the speed row (PLAN 6.2 vocoder choice, 8.4 row 15).**
- Evidence: research 02 s4.1 says HiFi-GAN and iSTFTNet are "near 26-28 billion MACs per second of audio" in the ONNX study, against Vocos at 47 B ONNX / 1.35 B PyTorch. The plan picks HiFi-GAN for Plan A and cites the Vocos number only. The plan never states the 26-28 B cost against its RTF < 0.3 target.

**10. "40 decodable CVC and CCVC words" (PLAN 4.2 Block B, 8.3 "10 new decodable words").**
- The list includes moon, seed, rain, boat and coin, which are vowel-team words, not CVC. Not a research claim; the plan's own list contradicts its label.

**11. E0 second listener is untrained, contrary to the research protocol (PLAN 7 "Judging"; research 03 s2.2 item 4; PLAN 8.2 item 4).**
- Research and PLAN 8.2 require "minimum 2 independent trained listeners". E0 uses Kamal, who the plan says is "not phonics-trained". The plan's rule (Kamal's Correct cannot approve alone) is partial mitigation, but the E0 pass rule still counts his votes.

**12. Definition-of-done bar changed without explanation (PLAN 8.4 rows 1-3; research 03 s2.4).**
- Research 03 s2.4 says 44/44 and 440 clips. PLAN 8.4 uses 46/46 and 460 clips. The research itself mixes "34/46" with "44/44", so the plan silently picked one. Needs a note.

**13. Dropped research facts relevant to the size and provenance decisions (research 02 s1).**
- tiny-voca was trained from scratch on 17.6 h of synthetic Qwen3-TTS speech. The plan cites tiny-voca as the size reference and says nothing about synthetic-data provenance, which is the same licence question the plan raises for ElevenLabs and Kokoro outputs.
- TinyTTS's training code is not public, and its 53x real-time figure is self-reported. The plan cites TinyTTS's 3.4 MB without either caveat.

**14. Some Commons IPA clips come from the UCLA archive, which the plan forbids (PLAN 4.4 vs research 01 s2 row 1).**
- Research 01 s2 says the Commons IPA clips include "UCLA archive clips". PLAN 4.4 excludes the UCLA archive (non-commercial) but allows Commons clips "under CC0 or CC BY only". A CC BY Commons file that is a UCLA clip would carry NC restrictions the file licence does not show. The plan has no rule for this.

**15. Facts in PLAN not found in any research file (PLAN 4.1, 4.3, 6.5).**
- `taleemabad-english-phonics/` "probably the same set" (PLAN 4.1): not in research. Plan says the names were compared, not the audio.
- Urdu clips "36 mp3, 76.6 s total (measured today)" (PLAN 4.1): not in research.
- Spark "GB10, 121 GB" (PLAN 6.5): cited as "memory notes", not in research.
- Common Phone "not TTS targets (mixed mics)" (PLAN 4.3): not in research.

**16. Gate calibration uses AK2 while its training consent is not on record (PLAN 8.1 calibration rule; 4.1; 10 risk 24).**
- The plan says AK2 training consent is "not on record" and asks for it in M0. PLAN 8.1 still calibrates gates on "accepted human clips (AK2 + OIS)". Evaluation use is not covered by the consent question either.

**17. Long held takes kept for training despite the teacher's ruling (PLAN 4.2 take plan, "1 longer (about 1.0 s, training only)").**
- Research 03 s1.2 and PLAN s12 item 3 say 1-1.5 s holds sounded "robotic, like an engine". The plan trains on 1.0 s takes without addressing whether they teach that style.

**18. Piper recipe flags come from a summary tool, not the raw doc (PLAN 6.3 steps 1-7; research 02 s5 header).**
- Research 02 says some pages were read "only through a summary tool". PLAN 6.3 presents the steps as a recipe. It does say "pin the commit and re-check every flag", so this is a caveat, not an error.

**19. Minor.**
- PLAN s2 says "(section 6.3)" for voice conversion; VC is section 6.4.
- README says "Whisper only catches letter names"; research 03 s2.1 says Whisper is also a real-word detector.
- PLAN 4.3 gives the MFA English ARPA model "CC BY 4.0"; research 01 says the model licence is "CC BY 4.0 (MFA default)" and the dictionary licence was not found. Not checked by me.

---

## Count

- Unsupported or contradicted claims: 16 (findings 1-8, 10, 11, 12, 15, 16, 17, 19 are counted as clear claims; 9, 13, 14, 18 are omissions or caveats).
- Top 5: (1) ReadingCraft use during recording and review; (2) "no open dataset exists" as fact; (3) duration bands called teacher rulings, with measured references outside them; (4) "two voices" extended from research's "one voice"; (5) model-size arithmetic error (8 M params at FP16 is about 16 MB, over the 10 MB cap).

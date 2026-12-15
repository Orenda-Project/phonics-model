# Round 10 data (public tier only)

## Connected speech: VCTK 0.92
- Source: CSTR VCTK Corpus, version 0.92, University of Edinburgh DataShare, https://doi.org/10.7488/ds/2645 (handle https://hdl.handle.net/10283/3443).
- Licence, checked 2026-12-15 on the official record (DataShare REST item metadata, field `dc.rights`): "Creative Commons Attribution 4.0 International Public License". The bundled README.txt line 59-60: "This corpus is licensed under the Creative Commons License: Attribution 4.0 International http://creativecommons.org/licenses/by/4.0/legalcode". Both files saved on spark in `data/vctk/` (README.txt, license_text.txt).
- Citation to keep with any released model: Yamagishi, Veaux, MacDonald (2019), CSTR VCTK Corpus (version 0.92), University of Edinburgh, CSTR, https://doi.org/10.7488/ds/2645.
- File: VCTK-Corpus-0.92.zip, 11,747,302,977 bytes, fetched from the DataShare bitstream (12 parallel range requests, joined). Only `mic1` flac + `txt` used.
- Not used: L2-ARCTIC, TIMIT, any Kaggle set, ReadingCraft-derived audio, any teacher or staff recording. LibriTTS-R not used in this round (not needed for the first run).

## Isolated sounds ("alone" flag)
Exactly the round 9 public training set: `round2/speaker_tiny/data/items8.pkl`, split `train`, collections other than `readingcraft` and `human_teacher` (1,040 clips, 47 sounds, 13 min; Chaski, web references and their voice conversions). Built by `scripts/build_iso10.py`.

## Labels
Text -> phonemes with espeak-ng en-gb (GPL; used offline only to make labels, never shipped) -> ids of the alba medium `phoneme_id_map`. Flag ids: 250 = alone, 251 = in a word (both unused symbol slots of the 256-symbol table; embeddings start fresh). Sequence: `^ _ FLAG _ phonemes... $`.

## Base checkpoint (why warm start, and its licence)
- Run A starts from the Piper en_GB alba medium checkpoint (`ckpt/en/en_GB/alba/medium/epoch=999-step=376000.ckpt`), not from scratch on VCTK. Reason: from scratch needs on the order of 1000+ epochs; the GPU is shared (about 2-4 s per step at batch 32), so we get a few thousand steps. alba already carries an encoder/decoder trained on connected speech; VCTK adds 109 speakers and the flags. A from-scratch VCTK-only run is the clean-provenance variant; it was not run (capacity).
- Licence chain (checked today at the sources): checkpoint repo `rhasspy/piper-checkpoints` README front matter `license: mit`. alba model card (rhasspy/piper-voices en/en_GB/alba/medium/MODEL_CARD): dataset https://datashare.ed.ac.uk/handle/10283/3270, licence CC BY 4.0 (DataShare record `dc.rights`: "Creative Commons License: Attribution 4.0 International"; it adds that the licence does not affect the voice talent's moral rights and any derogatory use is prohibited). alba was "finetuned from the U.S. English hifi_tts_92 base model" (Hi-Fi TTS, reader 92); Hi-Fi TTS licence on OpenSLR 109 page: CC BY 4.0. Attribution to keep: Alba speech corpus (Edinburgh DataShare 10283/3270), Hi-Fi TTS (OpenSLR 109), CSTR VCTK 0.92.

## Tier flags (open decisions for Kamal)
- The round-9 public isolated set includes speaker `iso_alice` (75 clips), a voice modelled on ElevenLabs output ("same open decision" per the coordinator). Run A therefore carries that flag too; treat A as public-tier only if Kamal clears iso_alice.
- Run F adds the 106 ear-approved voice-converted takes (`round2/vc_aug/approved.jsonl`, 107 listed, 1 skipped: sound `ng-k` has no speaker id). Their licence flags: river_voice_open_terms, teacher_derived_converted, elevenlabs_tts_origin (41), gpl_kaggle (4). **Any model trained on them is INTERNAL tier until Kamal decides.** They are mapped to the matching VCTK speaker id (v1..v6 = p225, p236, p266, p226, p243, p263), flag `alone`, each repeated 8x. No approved takes for m, f, zh.
- `round2/aug_safe/metadata_aug.csv` (another agent) is NOT used.

## Third isolated set (YouTube harvest, added in run J only)
`harvest/r2/approved.jsonl`: 216 clips (109 ear-correct, 107 unheard with v6 top-1 agreeing with the two-cue label), tier: 180 research (standard YouTube licence) + 36 cc. 29 harvest speakers folded into 3 shared speaker slots (hash of spk), flag alone, 2 rows per clip (432 rows). **Any model trained on these (run J) is INTERNAL only.** Run G is internal too (vc_aug takes). Run A is public-tier except the iso_alice flag above.
Known gap: no isolated clip of aw-au in any set; no approved clip for m, f, zh in vc_aug.
Listening-page audio: public human references (public web clips) + synthesized clips from models G and A (VCTK speaker p225, CC BY) + round 9 j9pub (Alice voice, for comparison). The G clips come from an internal-tier model: the page is for Kamal's ear review only, not for publishing.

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

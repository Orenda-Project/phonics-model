---
license: cc-by-nc-4.0
language: [en]
tags: [phonics, speech, audio-classification, onnx, education]
---
# Clean listener r4c (3 MB) - round 4, 2026-12-23

Trained ONLY on allow-listed data (allow-list 2026-12-22.1): no child speech, no ReadingCraft, no unclear-licence sets.
Includes the 313 VCTK cut-outs (CC BY 4.0) human-approved in bulk by the owner on 2026-12-22. Full source list: CLEAN_SOURCES.json.
Chain: s1r4 -> c5r4 -> teacher tfr4 -> student r4a (7000 steps) -> r4b (8000 steps, lr 5e-4) -> r4c (8000 steps, lr 2.5e-4, init r4b).
Picked by the rule written before scoring: dev-pool CV accept at ~10% wrong accept (r4c 63.8, r4b 62.6, r4a 60.4). The previous release r4b is in the r4b/ folder.

Scores (thresholds from the clean dev pool, applied unchanged):
| test | r4c | r4b | cls2 (round 3) | td5b (not clean, not released) |
|---|---|---|---|---|
| T2 accept, 897 clips | 37.5 | 36.1 | 32.0 | 84.8 |
| T2 wrong accept (macro) | 4.6 | 4.5 | 4.5 | 8.0 |
| T2 oracle (upper bound) | 56.1 | 55.7 | 51.5 | 90.2 |
| real isolated clips T1c accept / wrong | 40.1 / 6.9 | 36.8 / 6.3 | 39.5 / 6.6 | 54.6 / 8.0 |
| clean phone set g3 accept / consonants | 39.4 / 29.6 | 38.6 / 29.0 | 38.0 / 29.3 | 67.3 / 52.2 |
| child near-wrong accept (lower better) | 10.1 | 9.4 | 11.8 | 16.0 |
| real "muh" accept | 0.0 | 0.0 | 0.0 | 1.4 |

Clean but weaker than td5b. Known hole: short vowels (short-a 1/62, short-o 0/62, short-u 1/62 accepted on T2) and other
sounds with few clean isolated recordings. Use: see Quickstart. This model is a research preview, not the model in the live app.
onnx md5 00bebb6c04634386c232fcd33b604ba6

## Quickstart
```
pip install onnxruntime numpy soundfile
hf download oyekamal/phonics-listener-clean --local-dir listener
cd listener   # put a mono 16 kHz clip here as clip.wav
python example.py
```
Sound ids are in sids.json (for example cons-m, short-a). Verdict is correct / not_sure / wrong.
Never tell a child "wrong" on this model alone.

## Licence and credits
Model weights: CC BY-NC 4.0 (non-commercial), because one training set (L2-ARCTIC) is CC BY-NC 4.0.
Training data:
- CSTR VCTK Corpus 0.92 (CC BY 4.0), Yamagishi, Veaux, MacDonald, University of Edinburgh. Phone cut-outs made by this project.
- Common Phone, English part (CC0-1.0), phone-aligned subset of Mozilla Common Voice.
- L2-ARCTIC v5 (CC BY-NC 4.0), Zhao et al., Texas A&M University.
- Project-made signal processing (noise, reverb, band-limit, codec).
Teacher initialisation: facebook/wav2vec2-xlsr-53-espeak-cv-ft (Apache-2.0). Cut-out alignment: facebook/wav2vec2-lv-60-espeak-cv-ft (Apache-2.0).
No child speech and no recordings of unclear licence were used. Code: https://github.com/Orenda-Project/phonics-model

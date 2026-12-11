"""Phonemize 10 ordinary words with Piper's espeak front end (en-gb) -> data/words_ids.json. Run in .venv-piper."""
import json, os
from piper_tts.phonemize_espeak import EspeakPhonemizer
from piper_tts.phoneme_ids import phonemes_to_ids
R = os.path.expanduser("~/kamal/phonics-model"); cfg = json.load(open(f"{R}/ckpt/en/en_GB/alba/medium/config.json"))
words = ["cat", "ship", "moon", "dog", "sun", "rain", "bird", "thin", "jam", "queen"]
ph = EspeakPhonemizer(); out = {}
for w in words:
    p = ph.phonemize("en-gb-x-rp", w); p = p[0] if p and isinstance(p[0], list) else p
    out[w] = {"phonemes": "".join(p), "ids": phonemes_to_ids(p, cfg["phoneme_id_map"])}
json.dump(out, open(f"{R}/round1/data/words_ids.json", "w"), ensure_ascii=False, indent=1); print(out)

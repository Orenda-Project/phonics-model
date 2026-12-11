"""Round 2, Task A: negatives made with the UNTUNED Piper voice (en_GB alba medium). Run with .venv-piper:
   ~/kamal/phonics-model/.venv-piper/bin/python gen_piper_negs.py
Two kinds, both WRONG for the intended sound:
  letter_name : the letter NAME said as a word ("bee") when the sound /b/ was asked.
  added_vowel : a stop with a vowel added ("buh") when the bare sound was asked.
Each text is made in several variants (length scale, noise scale, noise width) so there is no single fixed clip.
Nobody has listened to these; they are labelled wrong by construction (text), not by ear."""
import json, os, sys, wave, itertools
from piper import PiperVoice, SynthesisConfig

ROOT = os.path.expanduser("~/kamal/phonics-model")
OUT = os.path.join(ROOT, "round2/data/clips/neg_piper")
os.makedirs(OUT, exist_ok=True)
VOICE = f"{ROOT}/voices/en/en_GB/alba/medium/en_GB-alba-medium.onnx"
voice = PiperVoice.load(VOICE)

# letter -> (spoken name, intended sid whose sound the child was asked for). The name is wrong for that sound.
LETTERS = [
 ("b", "bee", "stop-b"), ("c", "see", "stop-ck"), ("d", "dee", "stop-d"), ("f", "eff", "cons-f"), ("g", "gee", "stop-g"),
 ("h", "aitch", "cons-h"), ("j", "jay", "stop-j"), ("k", "kay", "stop-ck"), ("l", "el", "cons-l"), ("m", "em", "cons-m"),
 ("n", "en", "cons-n"), ("p", "pee", "stop-p"), ("q", "cue", "extra-qu"), ("r", "ar", "cons-r"), ("s", "ess", "cons-s"),
 ("t", "tee", "stop-t"), ("v", "vee", "cons-v"), ("w", "double you", "cons-w"), ("x", "ex", "extra-x"), ("y", "why", "cons-y"),
 ("z", "zee", "cons-z"),
 # short vowels: the letter name is the LONG vowel, so it is wrong when the short sound is asked
 ("a", "ay", "short-a"), ("e", "ee", "short-e"), ("i", "eye", "short-i"), ("o", "oh", "short-o"), ("u", "you", "short-u"),
]
ADDED = [("buh", "stop-b"), ("puh", "stop-p"), ("tuh", "stop-t"), ("duh", "stop-d"), ("kuh", "stop-ck"), ("guh", "stop-g"),
         ("juh", "stop-j"), ("chuh", "digraph-ch")]
# variants: (length_scale, noise_scale, noise_w_scale)
VARIANTS = [(1.0, 0.667, 0.8), (1.25, 0.667, 0.8), (1.0, 0.9, 1.0), (0.85, 0.5, 0.6), (1.5, 0.8, 0.9), (1.1, 0.4, 0.5)]
rows = []
def make(kind, text, sid, why, tag):
    for k, (ls, ns, nw) in enumerate(VARIANTS):
        fn = f"{kind}__{tag}__v{k}.wav"
        p = os.path.join(OUT, fn)
        cfg = SynthesisConfig(length_scale=ls, noise_scale=ns, noise_w_scale=nw)
        with wave.open(p, "wb") as wf:
            voice.synthesize_wav(text, wf, syn_config=cfg)
        rows.append({"path": p, "kind": kind, "text": text, "intended_sid": sid, "why": why, "variant": k,
                     "length_scale": ls, "noise_scale": ns, "noise_w": nw})
for letter, name, sid in LETTERS:
    make("letter_name", name, sid, f"letter name '{name}' said instead of the sound of '{letter}'", f"{letter}_{sid}")
for text, sid in ADDED:
    make("added_vowel", text, sid, f"stop with a vowel added ('{text}') instead of the bare sound", f"{text}_{sid}")
json.dump(rows, open(os.path.join(ROOT, "round2/data/piper_negs_raw.json"), "w"), indent=0)
print(len(rows), "clips")

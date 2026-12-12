"""fixed v6 evaluation pack: positives (test / val) and negatives with intended sound. Saved once, every model is scored on the same pack."""
import os, sys, json, pickle, collections, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib6 import *
import evalsets
rng = np.random.default_rng(606)
reg = [json.loads(l) for l in open(os.path.join(V6, "registry6.jsonl"))]; neg = [json.loads(l) for l in open(os.path.join(V6, "neg6.jsonl"))]
items = []
def add(name, typ, w, accept, spk="", grp="", split="", tag=""):
    items.append(dict(name=name, type=typ, accept=[S2I[a] if isinstance(a, str) else int(a) for a in accept], spk=spk, grp=grp, split=split, tag=tag, wave=prep(w)))
W = {}
def wave(r):
    if r["id"] not in W: W[r["id"]] = load16(r["path"])
    return W[r["id"]]
def partner(sid, acc):
    while True:
        p = evalsets.near_of(sid, rng)
        if p not in acc: return p
tails = {s: [r for r in reg if r["src"] == "hillenbrand" and r["split"] == s and r["id"].endswith(tuple(VOWEL_TAIL_KEYS))] for s in ("val", "test")}
def tail(split): return wave(tails[split][int(rng.integers(len(tails[split])))])
for split in ("test", "val"):
    pos = [r for r in reg if r["split"] == split and r["arm"] == "base"]
    for r in pos:
        nm = {"hillenbrand": ("H_child" if r["grp"] == "child" else "H_adult"), }.get(r["src"], "WEB_" + r["spk"] if split == "test" else "WEB_val")
        add(f"{split}:P:{nm}", "pos", wave(r), r["accept"], r["spk"], r["grp"], split, r["id"])
        # near-miss negative: this real sound claimed to be a neighbour sound
        add(f"{split}:N:near_{'H' if r['src']=='hillenbrand' else 'WEB'}", "NEAR", wave(r), [partner(r["sid"], r["accept"])], r["spk"], r["grp"], split, r["id"])
        # artefact on a random subset
        if r["src"] != "hillenbrand" or rng.random() < 0.45:
            k = list(ARTS)[int(rng.integers(len(ARTS)))]; add(f"{split}:N:art_{k}", "ART", artefact(wave(r), k, rng), r["accept"], r["spk"], r["grp"], split, r["id"])
        if r["sid"] in CONSONANT and r["src"] != "hillenbrand":
            add(f"{split}:N:added_vowel_synth", "AV", added_vowel(wave(r), tail(split), rng), r["accept"][:1], r["spk"], r["grp"], split, r["id"])
    for i in range(30 if split == "test" else 15):
        n = pink(int(rng.uniform(.3, 1) * SR), rng) * 10 ** (-rng.uniform(0, 3)); add(f"{split}:N:art_pure_noise", "ART", n, [int(rng.integers(47))], "", "", split, f"noise{i}")
for r in neg:
    key = {"letter_name": "LN", "letter_name_real": "LN", "added_vowel": "AV", "jugnu_known_wrong": "JUG"}[r["kind"]]
    if r["split"] == "train": continue
    nm = f"{r['split']}:N:" + {"letter_name": "ln_tts", "letter_name_real": "ln_real_alpha", "added_vowel": "av_tts", "jugnu_known_wrong": "jugnu"}[r["kind"]]
    add(nm, key, load16(r["path"]), [r["intended"]], r["spk"], "", r["split"], r["id"])
for r in reg:   # SoundScript = letter-name-like: negative test set
    if r["split"] == "negonly": add("test:N:ln_soundscript", "LN", wave(r), [r["sid"]], r["spk"], "", "test", r["id"])
# Chaski held-out speakers (crowd, NOT ear-checked): appended LAST so earlier items keep their random draws. type CHKN is outside the macro-AW average.
for r in reg:
    if r["arm"] == "chk" and r["split"] == "test":
        add("test:P:CHK", "pos", wave(r), r["accept"], r["spk"], "adult", "test", r["id"])
        add("test:N:near_CHK", "CHKN", wave(r), [partner(r["sid"], r["accept"])], r["spk"], "adult", "test", r["id"])
pickle.dump(items, open(os.path.join(V6, "evalpack6.pkl"), "wb"))
print(len(items), collections.Counter(i["name"] for i in items))

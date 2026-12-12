"""Chaski phoneme project (Kaggle, CC BY 4.0): crowd recordings of isolated phones, folder = unicode code points, file = <speaker>_x<cp>_<id>_audio.wav.
Only the English consonants are mapped (vowels are Spanish/Quechua-like, no clean English match; the rest are non-English phones, not used).
Writes 16 kHz clips to clips6/chaski/, label-quality flags to chaski_flags.json, and appends arm 'chk' rows to registry6.jsonl
(speaker-disjoint: every 5th speaker, in sorted order, is a held-out TEST speaker; the rest TRAIN)."""
import os, sys, json, glob, collections, hashlib, numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib6 import *
ROOT = os.path.join(KM, "data", "kaggle", "the-chaski-phoneme-project", "wavs_only")
MAP = {"x62": "stop-b", "x64": "stop-d", "x6b": "stop-ck", "x74": "stop-t", "x77": "cons-w", "x6a": "cons-y", "x68": "cons-h", "x6c": "cons-l", "x6d": "cons-m", "x6e": "cons-n", "x73": "cons-s", "x283": "digraph-sh"}
os.makedirs(os.path.join(V6, "clips6", "chaski"), exist_ok=True)
rows, flags = [], {}
for d, sid in MAP.items():
    for f in sorted(glob.glob(os.path.join(ROOT, d, "*.wav"))):
        b = os.path.basename(f); spk = "chk_" + b.split("_")[0]; cid = b.split("_")[2]
        y = load16(f); p = os.path.join(V6, "clips6", "chaski", f"{d}_{spk}_{cid}.wav"); sf.write(p, y, SR)
        fr = np.sqrt(np.convolve(y ** 2, np.ones(320) / 320, "same")); act = fr > fr.max() * 10 ** (-30 / 20)
        fl = []
        if act.sum() / SR > 1.6: fl.append("long_active_%.1fs" % (act.sum() / SR))      # word / carrier vowel / two sounds
        if act.sum() / SR < 0.12: fl.append("very_short")
        if (np.abs(y) > 0.99 * np.abs(y).max()).mean() > 0.01: fl.append("clipped")
        if np.percentile(fr, 10) > fr.max() * 10 ** (-20 / 20): fl.append("noisy_floor")  # background as loud as the sound
        flags[f"chk/{d}_{spk}_{cid}"] = dict(sid=sid, spk=spk, simple=fl)
        rows.append(dict(id=f"chk/{d}_{spk}_{cid}", path=p, sid=sid, accept=[sid], spk=spk, src="chaski", grp="adult", accent="unknown", arm="chk", dur=len(y) / SR))
spks = sorted({r["spk"] for r in rows}); test = {s for i, s in enumerate(spks) if i % 5 == 0}
for r in rows: r["split"] = "test" if r["spk"] in test else "train"
reg = [json.loads(l) for l in open(os.path.join(V6, "registry6.jsonl"))]; reg = [r for r in reg if r.get("arm") != "chk"] + rows
with open(os.path.join(V6, "registry6.jsonl"), "w") as f:
    for r in reg: f.write(json.dumps(r, ensure_ascii=False) + "\n")
json.dump(flags, open(os.path.join(V6, "chaski_flags.json"), "w"))
print(len(rows), "clips", len(spks), "speakers", len(test), "test speakers", collections.Counter(r["split"] for r in rows), collections.Counter(r["sid"] for r in rows))
print("simple flags", collections.Counter(x for v in flags.values() for x in (v["simple"] or ["none"])))
sp2 = collections.defaultdict(set)
for r in reg: sp2[r["spk"]].add(r["split"])
assert all(len(v) == 1 for v in sp2.values())

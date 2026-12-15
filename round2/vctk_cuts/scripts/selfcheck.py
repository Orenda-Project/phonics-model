"""Self-check: format of every kept cut and manifest/metadata consistency.
usage: python3 selfcheck.py [DIR] [MANIFEST] [CSV] [WAVDIR]   (defaults: batch-1 names manifest.jsonl metadata_cuts.csv wavs)"""
import os, sys, json, soundfile as sf
a = sys.argv[1:]; D = a[0] if a else os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MAN = a[1] if len(a) > 1 else "manifest.jsonl"; CSV = a[2] if len(a) > 2 else "metadata_cuts.csv"; WD = a[3] if len(a) > 3 else "wavs"
man = [json.loads(l) for l in open(f"{D}/{MAN}")]; meta = [l.rstrip("\n").split("|") for l in open(f"{D}/{CSV}")]
assert len(man) == len(meta) > 0, (len(man), len(meta))
for m, r in zip(man, meta):
    p = f"{D}/{WD}/{m['file']}"; assert os.path.exists(p), p
    i = sf.info(p); assert i.samplerate == 22050 and i.channels == 1 and i.subtype == "PCM_16", (p, i)
    assert r[0] == m["file"] and r[1] == m["speaker"] and r[1].startswith("vctk_")
    ids = r[2].split(); assert ids[:5] == ["1", "0", "250", "0", ids[4]] and ids[-2:] == ["0", "2"], r
    assert m["checks"]["pass"] and 0.04 <= m.get("dur", m.get("cut_len_s")) <= 0.6, m["file"]
    assert m["sound"] != "cons-w", "cons-w must be excluded"
    if "cut_len_s" in m: assert "accent" in m and "basis" in m
assert len(set(m["file"] for m in man)) == len(man)
print("OK", len(man), "cuts,", len({m["speaker"] for m in man}), "speakers,", len({m["sound"] for m in man}), "sounds")

"""Pairs for part 1: the owner's Alice conversions (spark ~/kamal/vc-phon/out, take ids 351-353 human, 361-363 course) vs their padded source wavs."""
import json, os, sys
H = os.path.expanduser("~/kamal/phonics-model")
V = os.path.join(H, "vcreview")
rc2sid = {}
for l in open(os.path.join(H, "refdata", "manifest.jsonl")):
    r = json.loads(l)
    if r["source"] == "readingcraft":
        rc2sid[r["src_file"].replace(".mp3", "")] = r["sid"]
TAKE = {("human", "seed"): 351, ("human", "seedf0"): 352, ("human", "cbvc"): 353, ("rc", "seed"): 361, ("rc", "seedf0"): 362, ("rc", "cbvc"): 363}
MODEL = {"seed": "Seed-VC", "seedf0": "Seed-VC f0 44k", "cbvc": "Chatterbox VC"}
import numpy as np, soundfile as sf
clean = os.path.join(V, "work", "alice_clean"); os.makedirs(clean, exist_ok=True)
out = []
out_dir = os.path.expanduser("~/kamal/vc-phon/out")
for f in sorted(os.listdir(os.path.join(V, "sources"))):
    stem = f[:-4]
    kind, name = stem.split("-", 1)
    kind = "human" if kind == "human" else "rc"
    sid = name if kind == "human" else rc2sid[name]
    for tag in ("seed", "seedf0", "cbvc"):
        c = os.path.join(out_dir, f"{stem}__{tag}.wav")
        if not os.path.exists(c):
            print("missing", c); continue
        cl = os.path.join(clean, f"{stem}__{tag}.wav")  # copy with the first 0.13 s zeroed: Seed-VC starts with a click (see REPORT); the real sound starts at 0.15 s or later
        y, sr = sf.read(c); y = np.array(y, dtype="float32"); y[: int(0.13 * sr)] = 0; sf.write(cl, y, sr)
        out.append({"id": f"{stem}__{tag}", "take": TAKE[(kind, tag)], "sid": sid, "origin": kind, "model": MODEL[tag], "voice": "Alice",
                    "src": os.path.join(V, "sources", f), "conv": cl, "conv_raw": c})
with open(os.path.join(V, "work", "pairs_alice.jsonl"), "w") as fo:
    for r in out:
        fo.write(json.dumps(r) + "\n")
print(len(out))

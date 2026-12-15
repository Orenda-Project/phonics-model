"""Isolated-sound rows for round 10 = exactly the round-9 PUBLIC training set (items8.pkl, split train, collections other than readingcraft / human_teacher).
Writes wavs (22.05 kHz, trimmed like round 2) + metadata_iso.csv with flag id 250 = "alone". Wrong-18 sounds repeated more.
usage: build_iso10.py OUTDIR [REP_BASE] [REP_WRONG]"""
import sys, os, pickle, json, numpy as np, soundfile as sf
OUT = sys.argv[1]; RB = int(sys.argv[2]) if len(sys.argv) > 2 else 4; RW = int(sys.argv[3]) if len(sys.argv) > 3 else 8
R = os.path.expanduser("~/kamal/phonics-model"); ALONE = 250
ids = json.load(open(f"{R}/round2/speaker_piper/scripts/ids2.json"))
WRONG = {"stop-p", "stop-ck", "stop-g", "cons-w", "extra-qu", "cons-f", "cons-s", "digraph-sh", "digraph-th-quiet", "cons-v", "cons-z", "digraph-th-voiced", "digraph-zh", "cons-h", "digraph-ng", "cons-l", "cons-r", "r-air"}
d = pickle.load(open(f"{R}/round2/speaker_tiny/data/items8.pkl", "rb")); BAD = {"readingcraft", "human_teacher"}
tr = [i for i in d["items"] if i["split"] == "train" and i["coll"] not in BAD]
os.makedirs(f"{OUT}/wavs", exist_ok=True); rows = []
for k, i in enumerate(tr):
    y = i["wav"].astype(np.float32); y = y / (np.abs(y).max() + 1e-9) * 0.9
    fi, fo = int(.005 * 22050), int(.02 * 22050)
    if len(y) < fo * 2: continue
    y[:fi] *= np.linspace(0, 1, fi); y[-fo:] *= np.linspace(1, 0, fo)
    fn = f"iso_{k:05d}.wav"; sf.write(f"{OUT}/wavs/{fn}", y, 22050, subtype="PCM_16")
    s = ids[i["sid"]]; row = " ".join(map(str, s[:2] + [ALONE, 0] + s[2:]))
    for _ in range(RW if i["sid"] in WRONG else RB): rows.append(f"{fn}|iso_{i['voice']}|{row}")
open(f"{OUT}/metadata_iso.csv", "w").write("\n".join(rows) + "\n")
print(len(tr), "clips", len(rows), "rows", len({i["sid"] for i in tr}), "sounds", flush=True)

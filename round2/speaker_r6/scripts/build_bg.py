"""Piper round 6 data d3 = d2 (261 converted Alice clips, 525 rows) + REAL b and g clips (spark .venv-a). Real clips = training-split real clips of stop-b (9: ReadingCraft 1, web 2, Chaski 6) and stop-g (4: teacher 1, ReadingCraft 1, web 2) from the tiny-speaker data;
same trimming as build_train.py (40 ms lead, 60 ms tail, fades, peak 0.9). Each real clip is repeated REP times in metadata.csv.  python -I build_bg.py [REP=4] [OUTNAME=d3]"""
import os, sys, json, pickle, shutil, numpy as np, soundfile as sf
R = os.path.expanduser("~/kamal/phonics-model"); SP = f"{R}/round2/speaker_piper"; sys.path.insert(0, f"{SP}/scripts"); from measures import active_span
REP = int(sys.argv[1]) if len(sys.argv) > 1 else 4; SR = 22050
ids = json.load(open(f"{SP}/scripts/ids2.json")); OUT = f"{SP}/data/" + (sys.argv[2] if len(sys.argv) > 2 else "d3")
if os.path.exists(OUT): shutil.rmtree(OUT)
shutil.copytree(f"{SP}/data/d2", OUT)
d = pickle.load(open(f"{R}/round2/speaker_tiny/data/items8.pkl", "rb")); n = {"stop-b": 0, "stop-g": 0}
with open(f"{OUT}/metadata.csv", "a") as f:
    for it in d["items"]:
        if it["split"] == "train" and it["kind"] == "real" and it["sid"] in n:
            y = it["wav"].astype(np.float32); s0, s1 = active_span(y, SR, -35.0); st = max(0, s0 - int(0.04 * SR)); en = min(len(y), s1 + int(0.06 * SR)); y = y[st:en].copy()
            fi, fo = int(.005 * SR), int(.02 * SR); y[:fi] *= np.linspace(0, 1, fi); y[-fo:] *= np.linspace(1, 0, fo); y = y / (np.abs(y).max() + 1e-9) * 0.9
            fn = "REAL__" + it["id"].replace("/", "__") + ".wav"; sf.write(f"{OUT}/wavs/{fn}", y, SR, subtype="PCM_16"); n[it["sid"]] += 1
            for _ in range(REP): f.write(f"{fn}|{it['sid']}|{' '.join(map(str, ids[it['sid']]))}\n")
print("real clips added", n, "rep", REP, "rows", sum(1 for _ in open(f"{OUT}/metadata.csv")))

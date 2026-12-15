"""Isolated rows from the YouTube-harvest approved clips (harvest/r2/approved.jsonl, read-only). 29 harvest speakers are folded into 3 shared speaker slots (hash of spk) because the speaker table has only 18 free slots; flag 250 alone; 2 rows per clip.
TIER: 180 clips research (standard YouTube licence) + 36 cc -> a model trained on them is INTERNAL. Hold-out by source video: scoring here is synthesis only, no harvest clip is scored. usage: build_harvest10.py OUTDIR"""
import sys, os, json, zlib, numpy as np, soundfile as sf, librosa
OUT = sys.argv[1]; R = os.path.expanduser("~/kamal/phonics-model"); H = f"{R}/harvest/r2"; ids = json.load(open(f"{R}/round2/speaker_piper/scripts/ids2.json")); rows = []; n = 0
for l in open(f"{H}/approved.jsonl"):
    r = json.loads(l)
    if r["sid"] not in ids: continue
    p = f"{H}/clips_n18/{r['spk']}/{r['sid']}/{r['clip']}.wav"
    if not os.path.exists(p): print("missing", p); continue
    y, sr = sf.read(p, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    if sr != 22050: y = librosa.resample(y, orig_sr=sr, target_sr=22050)
    y = y / (np.abs(y).max() + 1e-9) * 0.9; fi, fo = int(.005 * 22050), int(.02 * 22050); y[:fi] *= np.linspace(0, 1, fi); y[-fo:] *= np.linspace(1, 0, fo)
    fn = f"harv_{r['clip']}_{r['sid']}.wav"; sf.write(f"{OUT}/wavs/{fn}", y, 22050, subtype="PCM_16"); n += 1
    s = ids[r["sid"]]; row = " ".join(map(str, s[:2] + [250, 0] + s[2:])); spk = f"harv_{zlib.crc32(r['spk'].encode()) % 3}"
    rows += [f"{fn}|{spk}|{row}"] * 2
open(f"{OUT}/metadata_harv.csv", "w").write("\n".join(rows) + "\n"); print(n, "clips", len(rows), "rows")

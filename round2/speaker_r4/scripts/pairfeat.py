"""Paired signal features for rows that share file names (conv/copy/tiny_same). usage: pairfeat.py diag_dir row1 row2 row3 ..."""
import sys, os, glob, collections, numpy as np, json
sys.path.insert(0, os.path.dirname(__file__)); import stopfeat
d = sys.argv[1]; rows = sys.argv[2:]
keys = ["dur", "burst_t", "burst_rise", "burst_lvl", "rel_ms", "lead_ms", "tail_ms", "voiced_frac"]
F = {}
for r in rows:
    for p in glob.glob(f"{d}/{r}/*.wav"):
        y, sr = stopfeat.load(p); f = stopfeat.features(y, sr)
        if f: F[(r, os.path.basename(p))] = f
STOPS = ["stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"]
sid = {os.path.basename(c["path"]): c["sid"] for c in map(json.loads, open(f"{d}/clips.jsonl"))}
print("median over clips, per row:           " + " ".join(f"{k:>10s}" for k in keys))
for s in STOPS:
    for r in rows:
        L = [v for (rr, n), v in F.items() if rr == r and sid.get(n) == s]
        if L: print(f"{s:10s} {r:12s} n={len(L):2d} " + " ".join(f"{np.median([x[k] for x in L]):10.1f}" for k in keys))

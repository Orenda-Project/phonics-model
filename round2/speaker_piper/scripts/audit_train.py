"""Per-clip audit of round 1's converted training clips against their sources. venv-a on spark. usage: audit_train.py OUT.json"""
import json, os, sys, csv, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measures import *
R = os.path.expanduser("~/kamal/phonics-model"); D1 = f"{R}/round1"
src = {r["id"]: r for r in map(json.loads, open(f"{D1}/data/train_src.jsonl"))}
rows = []
for l in open(f"{D1}/data/metadata_A.csv"):
    f, sid, _ = l.strip().split("|"); cid = f[:-4]
    y = load(f"{D1}/data/wavs_A/{f}"); m = measure(y)
    s = src.get(cid); ms = measure(load(s["path"])) if s else {}
    rows.append({"file": f, "sid": sid, "spk": s["spk"] if s else None, "origin": s["origin"] if s else None,
                 **{k: m.get(k) for k in KEYS}, **{"src_" + k: ms.get(k) for k in ["dur", "voiced_frac", "hnr_db", "cog_hz", "hi4k", "F1", "F2", "flat"]}})
json.dump(rows, open(sys.argv[1], "w"))
print(len(rows))

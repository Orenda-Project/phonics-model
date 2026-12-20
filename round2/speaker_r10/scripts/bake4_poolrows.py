"""Build the ROWS file for bake4_feat.py: every bake3 pool take of the weak sounds + the LIVE and BAKE3 shipped wavs."""
import json, glob, os
S = os.path.expanduser("~/kamal/phonics-model/round2/speaker_r10")
WEAK = "digraph-ng digraph-zh cons-w digraph-th-quiet cons-s digraph-th-voiced stop-p stop-g".split()
rows = []; seen = set()
for f in glob.glob(f"{S}/res/bake3/pool/*.jsonl"):
    n = f.split("/")[-1]
    if n.startswith(("current", "vt")): continue
    for l in open(f):
        r = json.loads(l)
        if r["sid"] not in WEAK: continue
        i = "|".join(str(r[k]) for k in ("model", "sid", "T", "ns", "nw", "draw"))
        if i in seen: continue
        seen.add(i); rows.append({"id": i, "sid": r["sid"], "model": r["model"], "voice": r["voice"], "T": r["T"], "ns": r["ns"], "nw": r["nw"], "draw": r["draw"], "seed": r["seed"], "t5": r["t5"], "lv60_phones": r["phones"]})
for sid in WEAK:
    rows.append({"id": "LIVE|" + sid, "sid": sid, "wav": f"{S}/res/bake/Yg9_250fix_p228/best_clean/{sid}.wav"})
    rows.append({"id": "BAKE3|" + sid, "sid": sid, "wav": f"{S}/res/bake3/final_p228/best_clean/{sid}.wav"})
os.makedirs(f"{S}/res/bake4/feat", exist_ok=True)
open(f"{S}/res/bake4/feat/pool_weak.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows)); print(len(rows))

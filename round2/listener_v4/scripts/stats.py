"""data table for RESULTS.md: segments, speakers, children by corpus and split; per-sound counts."""
import os, sys, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v4lib import *
rows = collections.defaultdict(lambda: [0, set()]); per = collections.defaultdict(collections.Counter); ch = collections.defaultdict(lambda: [0, set()])
for n in ("so762", "cp"):
    p = Pack(os.path.join(V4, "work", n))
    for r in p.idx:
        k = (r["src"], r["split"]); rows[k][0] += 1; rows[k][1].add(r["spk"])
        if r["grp"] == "child": ch[k][0] += 1; ch[k][1].add(r["spk"])
        per[r["src"] + ":" + r["split"]][r["sid"]] += 1
out = {"rows": {f"{k[0]}/{k[1]}": [v[0], len(v[1])] for k, v in sorted(rows.items())}, "children": {f"{k[0]}/{k[1]}": [v[0], len(v[1])] for k, v in sorted(ch.items())},
       "train_per_sound_min_max": {}}
for k in per:
    c = per[k]; out["train_per_sound_min_max"][k] = [min(c.get(s, 0) for s in SIDS), max(c.values()), [s for s in SIDS if c.get(s, 0) < 100]]
json.dump(out, open(os.path.join(V4, "data_stats.json"), "w"), indent=1); print(json.dumps(out, indent=1))

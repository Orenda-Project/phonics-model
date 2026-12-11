"""Yardstick: how much do the same measures differ between two REAL takes of the same sound by the same speaker (teacher, 17 sounds with 2+ takes)?
Run in vcreview/ with ../.venv-a. Output results/natural_variation.json"""
import sys, os, json, itertools
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import vc_measure as M
V = os.path.abspath(os.path.join(HERE, "..")); H = os.path.abspath(os.path.join(V, ".."))
rows = [json.loads(l) for l in open(os.path.join(H, "refdata", "manifest.jsonl"))]
rows = [r for r in rows if r["source"] == "human_ak2"]
by = {}
for r in rows: by.setdefault(r["sid"], []).append(r)
cache = os.path.join(V, "work", "post_cache"); os.makedirs(cache, exist_ok=True)
out = []
allsrc = {r["path"]: M.posteriors(os.path.join(H, "refdata", r["path"]), cache) for r in rows}
for sid, rs in by.items():
    for a, b in itertools.combinations(rs, 2):
        fa, fb = M.clipfeat(os.path.join(H, "refdata", a["path"]), sid), M.clipfeat(os.path.join(H, "refdata", b["path"]), sid)
        Pa, Pb = allsrc[a["path"]], allsrc[b["path"]]
        oth = [M.dtw_cost(allsrc[o["path"]], Pb) for o in rows if o["sid"] != sid]
        d = {"sid": sid, "dur20_ratio": fb["dur20"] / fa["dur20"], "cog_lnratio": float(np.log(fb["cog"] / fa["cog"])), "hf3_diff": fb["hf3"] - fa["hf3"], "voiced_diff": fb["voiced"] - fa["voiced"],
             "burst_diff": fb["burst_rise"] - fa["burst_rise"], "tail_voiced_diff": fb["tail_voiced"] - fa["tail_voiced"], "dtw": M.dtw_cost(Pa, Pb), "dtw_other_median": float(np.median(oth))}
        if fa.get("F1") and fb.get("F1"):
            d["F1_ln"] = float(np.log(fb["F1"] / fa["F1"])); d["F2_ln"] = float(np.log(fb["F2"] / fa["F2"]))
        out.append(d)
json.dump(out, open(os.path.join(V, "results", "natural_variation.json"), "w"), indent=1)
def med(k, f=lambda x: x): 
    v = [f(d[k]) for d in out if k in d]; return float(np.median(v)), len(v)
print("pairs", len(out))
for k, f in [("dur20_ratio", lambda x: abs(np.log2(x))), ("cog_lnratio", abs), ("hf3_diff", abs), ("voiced_diff", abs), ("burst_diff", abs), ("tail_voiced_diff", abs), ("F1_ln", abs), ("F2_ln", abs)]:
    print(k, "median abs", med(k, f))
print("dtw ratio own/other", float(np.median([d["dtw"] / d["dtw_other_median"] for d in out])))

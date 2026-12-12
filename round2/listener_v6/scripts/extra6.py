"""before/after on the cleaned test: old T1 (102 rows: SoundScript as positives, UK labels strict) vs cleaned T1c; UK tolerant sensitivity. python extra6.py name1 name2 ..."""
import os, sys, json, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib6 import V6, SIDS, S2I
from metrics6 import load_pack
items = load_pack(); out = {}
UKTOL = {S2I["r-ar"]: [S2I["short-o"]], S2I["short-o"]: [S2I["aw-au"]]}
for name in sys.argv[1:]:
    Z = np.load(os.path.join(V6, "preds", name + ".npz")); P = Z["probs"]; top = np.argsort(-P[:, :47], 1)
    r = {}
    web = [k for k, i in enumerate(items) if i["split"] == "test" and i["type"] == "pos" and "WEB_" in i["name"]]; ss = [k for k, i in enumerate(items) if i["name"] == "test:N:ln_soundscript"]
    old1 = []; old3 = []
    for k in web:
        for a in items[k]["accept"]: old1.append(top[k, 0] == a); old3.append(a in top[k, :3])
    for k in ss: a = items[k]["accept"][0]; old1.append(top[k, 0] == a); old3.append(a in top[k, :3])
    r["old_T1_rows"] = len(old1); r["old_T1_top1"] = float(np.mean(old1)); r["old_T1_top3"] = float(np.mean(old3))
    r["SS_as_positive_top1"] = float(np.mean([top[k, 0] == items[k]["accept"][0] for k in ss]))
    t1 = [top[k, 0] in items[k]["accept"] for k in web]; r["T1c_top1"] = float(np.mean(t1))
    j = [k for k in web if "wh_j001" in items[k]["name"]]; rr = [k for k in web if "wh_r001" in items[k]["name"]]
    r["j001_strict"] = float(np.mean([top[k, 0] in items[k]["accept"] for k in j])); r["j001_tolerant"] = float(np.mean([top[k, 0] in items[k]["accept"] + sum([UKTOL.get(a, []) for a in items[k]["accept"]], []) for k in j]))
    r["r001"] = float(np.mean([top[k, 0] in items[k]["accept"] for k in rr]))
    out[name] = r; print(name, {k: round(v, 2) if isinstance(v, float) else v for k, v in r.items()})
json.dump(out, open(os.path.join(V6, "preds", "extra6.json"), "w"), indent=1)

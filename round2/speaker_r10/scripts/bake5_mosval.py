import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake5_lib import *
m = MOS(); man = json.load(open(f"{B3}/bar/manifest.json")); out = {"human": {}, "live": {}, "bake3": {}, "bake4": {}}
for s in man["sounds"]:
    sid = s["sid"]; L = [r["file"] for r in s["rumi"] if not r["synthetic"]] + [d["file"] for d in s["dataset"]]
    for f in L:
        y, sr = load(f"{B3}/bar/{f}"); out["human"].setdefault(sid, []).append({"f": f, "mos": m.score(y, sr), **flatness(y, sr), "dur": len(y) / sr})
for k, d in (("live", LIVE), ("bake3", f"{B3}/final_p228"), ("bake4", f"{S}/res/bake4/final_p228")):
    for f in sorted(glob.glob(f"{d}/best_clean/*.wav")):
        sid = os.path.basename(f)[:-4]; y, sr = load(f); out[k][sid] = {"mos": m.score(y, sr), **flatness(y, sr), "dur": len(y) / sr}
json.dump(out, open(f"{B5}/mosval.json", "w"), indent=1)
import statistics as st
hm = [r["mos"] for L in out["human"].values() for r in L]; print("human mean", round(st.mean(hm), 3), "n", len(hm))
for k in ("live", "bake3", "bake4"): print(k, round(st.mean(v["mos"] for v in out[k].values()), 3))
# paired per sound: human mean vs live
w = 0; n = 0
for sid, v in out["live"].items():
    if sid in out["human"]: n += 1; w += st.mean(r["mos"] for r in out["human"][sid]) > v["mos"]
print("sounds where human mean MOS > live:", w, "/", n)

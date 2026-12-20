import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake3_lib import *
import soundfile as sf
cr = Crit3(); m = json.load(open(f"{B3}/bar/manifest.json")); out = {}
for s in m["sounds"]:
    sid = s["sid"]; L = [r["file"] for r in s["rumi"] if not r["synthetic"]] + [d["file"] for d in s["dataset"]]
    for f in L:
        y, sr = sf.read(f"{B3}/bar/{f}", dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
        if sr != 22050: y = cr.librosa.resample(y, orig_sr=sr, target_sr=22050)
        ph = cr.phones(y); ver, top1, _ = cr.tf5(y, sid); out.setdefault(sid, []).append({"f": f, "phones": ph, "vowel": has_vowel(ph), "target": target_heard(sid, ph), "t5": round(ver, 3)})
json.dump(out, open(f"{B3}/bar/bar_phones.json", "w"), indent=0)
for sid, L in out.items(): print(sid.ljust(18), " | ".join(r["phones"] + ("/V" if r["vowel"] else "") + ":" + str(r["t5"]) for r in L))

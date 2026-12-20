"""Validate the held-out judge on HUMAN clips. usage: bake4_valid.py -> res/bake4/valid/human_vec.npz
Clips: vctk_cuts approved (CC BY 4.0, ear-confirmed) up to 60 per consonant, plus bar clips (res/bake3/bar, non-synthetic)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake4_lib import *
os.makedirs(f"{B4}/valid", exist_ok=True); fn = f"{B4}/valid/human_vec.npz"
J = Judge(); rows = []; cnt = {}
VC = f"{R}/round2/vctk_cuts"
for l in open(f"{VC}/manifest_approved.jsonl"):
    r = json.loads(l)
    if r["sound"] not in EXP or cnt.get(r["sound"], 0) >= 150: continue
    cnt[r["sound"]] = cnt.get(r["sound"], 0) + 1; rows.append(("vctk", r["sound"], f"{VC}/wavs_approved/{r['file']}", r["speaker"]))
m = json.load(open(f"{S}/res/bake3/bar/manifest.json"))
for s in m["sounds"]:
    if s["sid"] not in EXP: continue
    for r in s["rumi"]:
        if not r["synthetic"]: rows.append(("rumi", s["sid"], f"{S}/res/bake3/bar/{r['file']}", "rumi"))
    for d in s["dataset"]:
        if d["kind"] in ("vctk", "harvest"): rows.append(("bar_" + d["kind"], s["sid"], f"{S}/res/bake3/bar/{d['file']}", "bar"))
X, meta = [], []
for i, (src, sid, f, spk) in enumerate(rows):
    try: y, sr = load_wav(f)
    except Exception as e: print("skip", f, e); continue
    x, vt, vm = vec(J, y, sr); X.append(x); meta.append({"src": src, "sid": sid, "file": f, "spk": spk, "vt": vt, "vm": vm})
    if i % 200 == 0: print(i, len(rows), flush=True)
np.savez(fn, X=np.array(X)); json.dump(meta, open(fn.replace(".npz", "_meta.json"), "w")); print("DONE", len(X))
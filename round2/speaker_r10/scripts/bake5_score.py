"""Gauntlet F stage B: naturalness + held-out tail-vowel scores for every cheap-gate passer, the live takes and the human bar clips.
Writes res/bake5/scored.jsonl (rows: id, sid, mos, flux, sf, per, f0cv, vt_x, vt_t, vm_x, vm_t) and res/bake5/scored_ref.json (live + human). Resumable."""
import sys, os, glob
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake5_lib import *
from bake5_feat import feats2
import bake4_lib as b4
os.environ["HF_HOME"] = b4.B4 + "/hf"
m = MOS(); J = b4.Judge()
def allf(y, sr):
    f = J.feats(y, sr); return {"mos": m.score(y, sr), **flatness(y, sr), **feats2(y, sr), "vt_x": f["xlsr"]["vt"], "vt_t": f["timit"]["vt"], "vm_x": f["xlsr"]["vm"], "vm_t": f["timit"]["vm"]}
if "ref" in sys.argv:
    out = {"live": {}, "human": {}}; man = json.load(open(f"{B3}/bar/manifest.json"))
    for sid in json.load(open(f"{LIVE}/best_clean.json")): y, sr = load(f"{LIVE}/best_clean/{sid}.wav"); out["live"][sid] = allf(y, sr)
    for s in man["sounds"]:
        for f in [r["file"] for r in s["rumi"] if not r["synthetic"]] + [d["file"] for d in s["dataset"]]:
            y, sr = load(f"{B3}/bar/{f}"); out["human"].setdefault(s["sid"], []).append({"f": f, **allf(y, sr)})
    json.dump(out, open(f"{B5}/scored_ref.json", "w"), indent=1); print("ref done"); sys.exit()
fn = f"{B5}/scored.jsonl"; done = set(json.loads(l)["id"] for l in open(fn)) if os.path.exists(fn) else set(); rows = {}
for f in glob.glob(f"{B5}/pool/*.jsonl"):
    for l in open(f):
        try: r = json.loads(l)
        except Exception: continue
        if r.get("pass") and r["id"] not in done: rows[r["id"]] = r
print("to score", len(rows), flush=True); buf = []
for i, (id_, r) in enumerate(rows.items()):
    y, sr = load(f"{B5}/pool/{r['wav']}"); buf.append({"id": id_, "sid": r["sid"], **allf(y, sr)})
    if len(buf) >= 40 or i == len(rows) - 1:
        open(fn, "a").write("".join(json.dumps(x) + "\n" for x in buf)); buf = []; print(i + 1, len(rows), flush=True)

"""Selection for bake4 (per weak sound). Selector measures = xlsr-recogniser classifier A (P of target, top-1) + its tail vowel vt_x (+ bake3's tf5 where the row has it). NEVER timit classifier B / AB / vt_t: those belong to the judge.
usage: bake4_select.py NAME FEATPREFIX [FEATPREFIX ..]   (run where the feat npz parts are, loads classifiers from res/bake4/judge)
  -> res/bake4/NAME/<sid>.wav (rendered, peak-normalised .9 like bake3) + selection.json. The bake3 take is a candidate; it wins ties (a win needs a strictly better key).
Key: (A says target is top-1 and PA >= .3, round(PA,1), -round(vt_x,1) for tail sounds, PA).   Rows from cut variants have "wav"; others are re-rendered from settings."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake4_lib import *
import bake4_rank as K, soundfile as sf, collections, shutil
name = sys.argv[1]; prefs = sys.argv[2:]; JD = f"{B4}/judge"
TAIL = {"cons-s", "digraph-ng", "digraph-zh"}
rows = []
for p in prefs:
    X, M = K.load_parts(p); M = K.score(X, M, JD); rows += M
by = collections.defaultdict(list)
for r in rows: by[r["sid"]].append(r)
def key(r):
    sid = r["sid"]; pa = r["PA"]
    if pa != pa: return (-1,)
    return (r["top_A"] == sid and pa >= 0.3, round(pa, 1), -round(r["vt_x"], 1) if sid in TAIL else 0, pa + (1e-6 if r["id"].startswith("BAKE3") else 0))
def wkey(r):   # cons-w has no human-trained class: selection side = xlsr w-token peak + xlsr tail only (timit wt / vt_t stay with the judge); ties -> length near 0.30 s; bake3 wins exact ties
    return (r["wx"] >= 0.9 and r["vt_x"] <= 0.1, round(r["wx"], 1), -round(r["vt_x"], 1), -abs(r["dur"] - 0.30) // 0.05, 1e-6 if r["id"].startswith("BAKE3") else 0)
OUT = f"{B4}/{name}"; os.makedirs(OUT, exist_ok=True); sel = {}; syn = {}
for sid, L in sorted(by.items()):
    best = max(L, key=wkey if sid == "cons-w" else key); sel[sid] = {k: best[k] for k in best if k in ("id", "model", "T", "ns", "nw", "draw", "seed", "PA", "PB", "PAB", "vt_x", "vt_t", "t5", "wav", "src_id", "wx", "wt", "dur")}; sel[sid]["source"] = best["id"].split("|")[0] if "model" not in best else best["model"]
    if best["id"].startswith("BAKE3"): continue
    if "wav" in best: y, sr = load_wav(best["wav"])
    else:
        k = best["model"]
        if k not in syn:
            onx = f"{S}/exports/{k}_fixnoise.onnx"
            for d in (f"{S}/res/bake3/exports", f"{B4}/exports"):
                if not os.path.exists(onx): onx = f"{d}/{k}_fixnoise.onnx"
            syn[k] = Synth(onx, "vctk_p228")
        y = syn[k].render(sid, best["T"], best["ns"], best["nw"], best["seed"]); sr = 22050
    sf.write(f"{OUT}/{sid}.wav", y / (np.abs(y).max() + 1e-9) * 0.9, sr, subtype="PCM_16")
json.dump(sel, open(f"{OUT}/selection.json", "w"), indent=1); print(name, {s: (v["source"], round(v["PA"], 2) if v["PA"] == v["PA"] else None) for s, v in sel.items()})

"""Consensus selection (round 5+): selection views = xlsr classifier A (+ its tail) AND bake3's critics (lv-60 phones + teacher_tf5). The timit classifier B / AB / vt_t stay with the judge.
usage: bake4_cons.py NAME TOPN FEATPREFIX..   -> shortlist = TOPN rows per weak sound by A-key (+ all pool rows already carry lv-60 phones and t5), score the rest with Crit3,
 pick by key (lv-60 target heard and (for tail sounds) no vowel, t5 >= .5, A top-1 == sound and PA >= .3, round(PA,1), -round(vt_x,1), PA); bake3's take is a candidate and wins exact ties.
 writes res/bake4/NAME/{sid}.wav + selection.json (+ res/bake4/feat/NAME_cross.jsonl cache)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake3_lib import *     # R, S, Crit3, Synth, has_vowel, target_heard, EXP (bake3 versions; sets HF_HOME to R/hf-cache)
import bake4_lib as B
import bake4_rank as K, soundfile as sf, collections
B4 = B.B4; name, topn = sys.argv[1], int(sys.argv[2]); prefs = sys.argv[3:]; JD = f"{B4}/judge"; TAIL = {"cons-s", "digraph-ng", "digraph-zh"}
os.environ["HF_HUB_OFFLINE"] = "1"
rows = []
for p in prefs:
    X, M = K.load_parts(p); rows += K.score(X, M, JD)
by = collections.defaultdict(list)
ONLY = os.environ.get("SIDS", "").split(",") if os.environ.get("SIDS") else None
for r in rows:
    if ONLY is None or r["sid"] in ONLY: by[r["sid"]].append(r)
def akey(r):
    pa = r["PA"]; wx = r.get("wx", 0)
    if r["sid"] == "cons-w": return (r["wx"] >= .9 and r["vt_x"] <= .1, round(r["wx"], 1), -round(r["vt_x"], 1))
    return (-1,) if pa != pa else (r["top_A"] == r["sid"] and pa >= .3, round(pa, 1), -round(r["vt_x"], 1) if r["sid"] in TAIL else 0, pa)
short = []
for sid, L in by.items(): short += sorted(L, key=akey, reverse=True)[:topn] + [r for r in L if r["id"].startswith("BAKE3")]
seen = set(); short = [r for r in short if not (r["id"] in seen or seen.add(r["id"]))]
cache = f"{B4}/feat/{name}_cross.jsonl"; done = {}
if os.path.exists(cache):
    for l in open(cache): d = json.loads(l); done[d["id"]] = d
cr = Crit3(); syn = {}
def render(r):
    if r["id"].startswith("BAKE3"): y, sr = sf.read(f"{S}/res/bake3/final_p228/best_clean/{r['sid']}.wav", dtype="float32"); return y
    if "wav" in r: y, sr = sf.read(r["wav"], dtype="float32"); return y
    k = r["model"]
    if k not in syn:
        onx = f"{S}/exports/{k}_fixnoise.onnx"
        for d in (f"{S}/res/bake3/exports", f"{B4}/exports"):
            if not os.path.exists(onx): onx = f"{d}/{k}_fixnoise.onnx"
        syn[k] = Synth(onx, "vctk_p228")
    return syn[k].render(r["sid"], r["T"], r["ns"], r["nw"], r["seed"])
for i, r in enumerate(short):
    if r["id"] in done: continue
    y = render(r); ph = cr.phones(y); ver, top1, _ = cr.tf5(y, r["sid"]); d = {"id": r["id"], "lv_phones": ph, "lv_vowel": has_vowel(ph), "lv_target": target_heard(r["sid"], ph), "t5": round(ver, 4), "t5top1": top1}
    done[r["id"]] = d; open(cache, "a").write(json.dumps(d) + "\n")
    if i % 50 == 0: print(i, len(short), flush=True)
def key(r):
    d = done[r["id"]]; sid = r["sid"]; clean = d["lv_target"] and (not d["lv_vowel"] if sid in B.EXP else True)
    base = (clean and d["t5"] >= .5, d["t5top1"] == sid)
    if sid == "cons-w": return base + (r["wx"] >= .9 and r["vt_x"] <= .1, round(r["wx"], 1), -round(r["vt_x"], 1), -abs(r["dur"] - .3) // .05, 1e-6 if r["id"].startswith("BAKE3") else 0)
    pa = r["PA"]; return base + ((r["top_A"] == sid and pa >= .3) if pa == pa else False, round(pa, 1) if pa == pa else -1, -round(r["vt_x"], 1) if sid in TAIL else 0, (pa if pa == pa else 0) + (1e-6 if r["id"].startswith("BAKE3") else 0))
OUT = f"{B4}/{name}"; os.makedirs(OUT, exist_ok=True); sel = {}
for sid, L in sorted(by.items()):
    L = [r for r in short if r["sid"] == sid]; best = max(L, key=key); d = done[best["id"]]
    sel[sid] = {k: best[k] for k in best if k in ("id", "model", "T", "ns", "nw", "draw", "seed", "PA", "PB", "PAB", "vt_x", "vt_t", "wx", "wt", "dur", "wav", "src_id")}; sel[sid].update(d); sel[sid]["source"] = best.get("model", best["id"].split("|")[0])
    if best["id"].startswith("BAKE3"): continue
    y = render(best); sf.write(f"{OUT}/{sid}.wav", y / (np.abs(y).max() + 1e-9) * 0.9, 22050, subtype="PCM_16")
json.dump(sel, open(f"{OUT}/selection.json", "w"), indent=1)
for s, v in sel.items(): print(s.ljust(18), v["source"].ljust(10), "PA", None if v["PA"] != v["PA"] else round(v["PA"], 2), "lv:", v["lv_phones"], "tgt", v["lv_target"], "vow", v["lv_vowel"], "t5", v["t5"])

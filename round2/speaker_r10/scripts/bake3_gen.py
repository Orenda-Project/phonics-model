"""Candidate pool for bake3. usage: bake3_gen.py MODEL VOICE MODE [ARG]
 MODE grid  DRAWS0-DRAWS1 : fresh takes, grid T x ns{.2,.5,.8} x nw{0,.3} x draws k in [k0,k1)  (seeds = crc32 of the same name recipe as bake2, so k<2 reproduces bake2 takes)
 MODE rescore            : re-render every bake2 search row (model, voice) and score it with tf5 (phones/vowel/target come from the bake2 row)
 MODE sids S1,S2 k0-k1   : extra draws for chosen sounds, a denser grid (ns .1 .3 .5 .7 .9, nw 0 .15 .3 .6)
Each row: settings + seed + phones, vowel, target (phone recogniser), tf5 p(correct), tf5 top1. Writes res/bake3/pool/<MODEL>_<VOICE>_<MODE>.jsonl (resumable). No wavs kept."""
import sys, os, time; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake3_lib import *
MODEL, VOICE, MODE = sys.argv[1:4]; ARG = sys.argv[4:]
OUT = f"{B3}/pool"; os.makedirs(OUT, exist_ok=True); tag = MODE if MODE != "sids" else "sids_" + ARG[0].replace(",", "+")[:60] + "_" + ARG[1]
fn = f"{OUT}/{MODEL}_{VOICE}_{tag}.jsonl"; done = set()
if os.path.exists(fn):
    for l in open(fn):
        r = json.loads(l); done.add((r["sid"], r["T"], r["ns"], r["nw"], r["draw"]))
ONX = f"{S}/exports/{MODEL}_fixnoise.onnx"
if not os.path.exists(ONX): ONX = f"{B3}/exports/{MODEL}_fixnoise.onnx"
syn = Synth(ONX, VOICE); cr = Crit3(); t0 = time.time(); n = 0
def jobs():
    if MODE == "grid":
        k0, k1 = map(int, ARG[0].split("-"))
        for sid in syn.ids:
            if MODEL == "Yg7_500" and sid not in EXP: continue
            for T in (GRID_T_STOP if sid in STOPSET else GRID_T):
                for ns in (0.2, 0.5, 0.8):
                    for nw in (0.0, 0.3):
                        for k in range(k0, k1): yield sid, T, ns, nw, k
    elif MODE == "rescore":
        for f in glob.glob(f"{S}/res/bake2/search/{MODEL}_{VOICE}.jsonl"):
            for l in open(f):
                r = json.loads(l); yield r["sid"], r["T"], r["ns"], r["nw"], r["draw"], r
    elif MODE == "sids":
        k0, k1 = map(int, ARG[1].split("-"))
        for sid in ARG[0].split(","):
            for T in (GRID_T_STOP if sid in STOPSET else GRID_T):
                for ns in (0.1, 0.3, 0.5, 0.7, 0.9):
                    for nw in (0.0, 0.15, 0.3, 0.6):
                        for k in range(k0, k1): yield sid, T, ns, nw, k
buf = []
for j in jobs():
    sid, T, ns, nw, k = j[:5]
    if (sid, T, ns, nw, k) in done: continue
    old = j[5] if len(j) > 5 else None
    seed = old["seed"] if old else zlib.crc32(f"{MODEL}|{VOICE}|{sid}|T{T}|ns{ns}|nw{nw}|d{k}".encode())
    y = syn.render(sid, T, ns, nw, seed)
    ph = old["phones"] if old else cr.phones(y)
    ver, top1, ptop = cr.tf5(y, sid)
    buf.append({"model": MODEL, "voice": VOICE, "sid": sid, "T": T, "ns": ns, "nw": nw, "draw": k, "seed": seed, "ls": syn.ls_for(sid, T), "dur": round(syn.dur(y), 3), "phones": ph,
                "vowel": has_vowel(ph), "target": target_heard(sid, ph), "t5": round(ver, 4), "t5top1": top1})
    n += 1
    if len(buf) >= 100:
        open(fn, "a").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in buf)); buf = []; print(f"{MODEL} {tag} {n} takes {n/(time.time()-t0):.1f}/s", flush=True)
open(fn, "a").write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in buf)); print("DONE", MODEL, VOICE, tag, n, flush=True)

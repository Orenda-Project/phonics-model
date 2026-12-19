"""Wider take search. usage: bake2_search.py MODEL VOICE [DRAWS] [SOUNDSET]   MODEL = export tag (exports/<MODEL>_fixnoise.onnx)
Grid per sound: target duration x noise_scale {.2,.5,.8} x noise_w {0,.3} x DRAWS seeds; every take is scored by the phone critic and the teacher v6.
Writes res/bake2/search/<MODEL>_<VOICE>.jsonl (resumable, one row per take: settings, seed, phones, vowel, target, v6). Wavs are NOT kept: re-render from (settings, seed) with bake2_lib.Synth.render."""
import sys, os, json, zlib, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake2_lib import *
MODEL, VOICE = sys.argv[1:3]; DRAWS = int(sys.argv[3]) if len(sys.argv) > 3 else 2
NS = [0.2, 0.5, 0.8]; NW = [0.0, 0.3]
OUT = f"{S}/res/bake2/search"; os.makedirs(OUT, exist_ok=True); fn = f"{OUT}/{MODEL}_{VOICE}.jsonl"
done = set()
if os.path.exists(fn):
    for l in open(fn): done.add(json.loads(l)["sid"])
syn = Synth(f"{S}/exports/{MODEL}_fixnoise.onnx", VOICE); cr = Critics(); t0 = time.time(); n = 0
sids = [s for s in syn.ids if s not in done and (s in EXP or MODEL != 'Yg7_500')]   # Yg7_500: consonants only (time)
for sid in sids:
    rows = []
    for T in (GRID_T_STOP if sid in STOPSET else GRID_T):
        for ns in NS:
            for nw in NW:
                for k in range(DRAWS):
                    name = f"{MODEL}|{VOICE}|{sid}|T{T}|ns{ns}|nw{nw}|d{k}"; seed = zlib.crc32(name.encode())
                    y = syn.render(sid, T, ns, nw, seed); ph = cr.phones(y); ver, top1 = cr.v6ver(y, sid)
                    rows.append({"model": MODEL, "voice": VOICE, "sid": sid, "T": T, "ns": ns, "nw": nw, "draw": k, "seed": seed, "ls": syn.ls_for(sid, T), "dur": round(syn.dur(y), 3),
                                 "phones": ph, "vowel": has_vowel(ph), "target": target_heard(sid, ph), "v6": round(ver, 4), "top1": top1})
    with open(fn, "a") as f: f.write("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    n += len(rows); print(f"{MODEL} {VOICE} {sid}: {len(rows)} takes, clean {sum(r['target'] and not r['vowel'] for r in rows)}, {n/(time.time()-t0):.1f} takes/s", flush=True)
print("DONE", MODEL, VOICE)

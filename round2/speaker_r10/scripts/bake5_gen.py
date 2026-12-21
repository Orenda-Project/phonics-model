"""Gauntlet F stage A (res/bake5). Candidate pool for natural, vowel-free takes.
usage: bake5_gen.py new MODEL SIDS|all [K]   fresh grid: ls {.85,1,1.15} x ns {.5,.65,.8} x nw {.4,.65,.9} x K seeds, natural duration (length_scale, no squeeze), silence trimmed
       bake5_gen.py old MODEL [N]            re-render N rows per sound from the bake3/bake4 pools (seeded sample) that pass the cheap gate
       bake5_gen.py live                     reference rows for the live takes (same critics)
Cheap gate (per sound, relative to the live take under the same critics): target heard if live's was, no vowel if live had none, tf5 p >= live-0.05, top1 same as live if live's top1 == sound, p >= .5.
Passers: wav saved to res/bake5/pool/<tag>/<sid>/<id>.wav. Run with ~/kamal/sound-garden-listen/venv/bin/python -I, nice 10."""
import sys, os, zlib, random, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake3_lib import *      # Crit3, Synth, EXP, has_vowel, target_heard, STOPSET ...
from bake5_lib import *
import soundfile as sf
from bake5_feat import feats2
def trim(y, sr=22050, pre=0.03, post=0.06):
    a = np.where(np.abs(y) > 0.02 * np.abs(y).max())[0]
    if not len(a): return y
    i0 = max(0, a[0] - int(pre * sr)); i1 = min(len(y), a[-1] + 1 + int(post * sr)); y = y[i0:i1].copy()
    n = min(int(0.012 * sr), len(y) // 4); y[:n] *= np.linspace(0, 1, n); m = min(int(0.04 * sr), len(y) // 3); y[-m:] *= np.linspace(1, 0, m)
    return y / (np.abs(y).max() + 1e-9) * 0.9
def cheap(r, L):
    if r["t5"] < 0.5: return False
    if L is None: return True
    if L["target"] and not r["target"]: return False
    if not L["vowel"] and r["vowel"]: return False
    if r["t5"] < L["t5"] - 0.05: return False
    if L["t5top1"] == r["sid"] and r["t5top1"] != r["sid"]: return False
    return True
def live_rows(): return {json.loads(l)["sid"]: json.loads(l) for l in open(f"{B3}/pool/current_scored.jsonl")}
def onnx_for(model):
    for d in (f"{S}/exports", f"{B3}/exports", f"{S}/res/bake4/exports"):
        if os.path.exists(f"{d}/{model}_fixnoise.onnx"): return f"{d}/{model}_fixnoise.onnx"
    raise SystemExit("no onnx " + model)
if __name__ == "__main__":
    mode = sys.argv[1]; os.makedirs(f"{B5}/pool", exist_ok=True); cr = Crit3(); LIVE_R = live_rows(); t0 = time.time(); n = 0; npass = 0
    if mode == "live":
        out = {}
        for sid in LIVE_R:
            y, sr = sf.read(f"{LIVE}/best_clean/{sid}.wav", dtype="float32"); out[sid] = {**LIVE_R[sid], **feats2(y, sr)}
        json.dump(out, open(f"{B5}/live_ref.json", "w"), indent=1); print("live", len(out)); sys.exit()
    MODEL = sys.argv[2]; VOICE = "vctk_p228"; syn = Synth(onnx_for(MODEL), VOICE)
    tag = f"{mode}_{MODEL}"; fn = f"{B5}/pool/{tag}.jsonl"; done = set()
    if os.path.exists(fn):
        for l in open(fn): done.add(json.loads(l)["id"])
    def jobs():
        if mode == "new":
            sids = list(syn.ids) if sys.argv[3] == "all" else sys.argv[3].split(","); K = int(sys.argv[4]) if len(sys.argv) > 4 else 5
            for sid in sids:
                for ls in (0.85, 1.0, 1.15):
                    for ns in (0.5, 0.65, 0.8):
                        for nw in (0.4, 0.65, 0.9):
                            for k in range(K): yield dict(sid=sid, ls=ls, ns=ns, nw=nw, draw=k, seed=zlib.crc32(f"b5|{MODEL}|{sid}|ls{ls}|ns{ns}|nw{nw}|d{k}".encode()), T=None)
        else:
            N = int(sys.argv[3]) if len(sys.argv) > 3 else 40; rows = []
            for f in glob.glob(f"{B3}/pool/{MODEL}_*.jsonl"):
                if f.endswith(("vt.jsonl", "current_scored.jsonl")): continue
                for l in open(f): rows.append(json.loads(l))
            by = {}
            for r in rows:
                if cheap(r, LIVE_R.get(r["sid"])): by.setdefault(r["sid"], []).append(r)
            rnd = random.Random(0)
            for sid, L in by.items():
                rnd.shuffle(L)
                for r in L[:N]: yield dict(sid=sid, ls=None, ns=r["ns"], nw=r["nw"], draw=r["draw"], seed=r["seed"], T=r["T"])
    buf = []
    for j in jobs():
        sid = j["sid"]; id_ = f"{sid}|{j['ls']}|{j['T']}|{j['ns']}|{j['nw']}|{j['draw']}|{j['seed']}"
        if id_ in done: continue
        ls = j["ls"] if j["ls"] is not None else syn.ls_for(sid, j["T"])
        y = trim(syn.syn(sid, j["ns"], ls, j["nw"], j["seed"]))
        ph = cr.phones(y); ver, top1, _ = cr.tf5(y, sid)
        r = {"id": id_, "model": MODEL, "voice": VOICE, "mode": mode, "sid": sid, "ls": round(float(ls), 4), "T": j["T"], "ns": j["ns"], "nw": j["nw"], "draw": j["draw"], "seed": j["seed"], "dur": round(len(y) / 22050, 3),
             "phones": ph, "vowel": has_vowel(ph), "target": target_heard(sid, ph), "t5": round(ver, 4), "t5top1": top1}
        r["pass"] = bool(cheap(r, LIVE_R.get(sid)))
        if r["pass"]:
            r.update({k: v for k, v in feats2(y, 22050).items()}); os.makedirs(f"{B5}/pool/{tag}/{sid}", exist_ok=True)
            r["wav"] = f"{tag}/{sid}/{zlib.crc32(id_.encode()):08x}.wav"; sf.write(f"{B5}/pool/{r['wav']}", y, 22050, subtype="PCM_16"); npass += 1
        buf.append(r); n += 1
        if len(buf) >= 50:
            open(fn, "a").write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in buf)); buf = []; print(tag, n, "takes", npass, "pass", f"{n/(time.time()-t0):.1f}/s", flush=True)
    open(fn, "a").write("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in buf)); print("DONE", tag, n, npass, flush=True)

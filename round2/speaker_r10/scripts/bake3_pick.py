"""Selection for bake3 (selection critic only: tf5 p(correct) + phone recogniser; never WavLM/tailvowel, those belong to the judge).
usage: bake3_pick.py score_current                -> res/bake3/pool/current_scored.jsonl (the shipped Yg9_250 p228 best_clean takes, same critics)
       bake3_pick.py pick NAME [--exclude-models A,B] [--only-sids s1,s2]   -> res/bake3/NAME/{<sid>.wav, selection.json}; the shipped take is a candidate too (a win needs a strictly better key)
Key, consonants (EXP sounds): (clean and tf5 p >= .3, clean = target heard and no vowel after it, tf5 p rounded to .02, tf5 top1 == sound, tf5 p).  Vowels: (target heard and p >= .5, p >= .5, p rounded to .02, top1 == sound, p).
The rounding stops winner's-curse picks on a .999 vs .998 difference; ties go to the current take."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake3_lib import *
import soundfile as sf, shutil
CUR = f"{S}/res/bake/Yg9_250fix_p228"
def key(r):
    q = round(r["t5"] / 0.05) * 0.05; cur = r["src"] == "current"; top = r["t5top1"] == r["sid"]; t = r["t5"] + (1e-6 if r["src"] == "current" else 0)
    if r["sid"] in EXP:
        clean = bool(r["target"] and not r["vowel"]); vt = r.get("vt")
        return (clean and r["t5"] >= 0.5, clean, bool(r["target"]), -round(vt / 0.1) if vt is not None else -99, q, cur, top, t)
    return (bool(r["target"]) and r["t5"] >= 0.5, r["t5"] >= 0.5, q, cur, top, t)
def load_pool(excl=()):
    rows = []
    for f in sorted(glob.glob(f"{B3}/pool/*.jsonl")):
        if f.endswith(("current_scored.jsonl", "vt.jsonl")): continue
        for l in open(f):
            r = json.loads(l); r["src"] = "pool"
            if r["model"] in excl: continue
            rows.append(r)
    for l in open(f"{B3}/pool/current_scored.jsonl"): r = json.loads(l); r["src"] = "current"; rows.append(r)
    vt = {}
    if os.path.exists(f"{B3}/pool/vt.jsonl"):
        for l in open(f"{B3}/pool/vt.jsonl"): v = json.loads(l); vt[(v["model"], v["sid"], v["T"], v["ns"], v["nw"], v["draw"])] = (v["vt"], v["vm"])
    cv = json.load(open(f"{B3}/pool/current_vt.json")) if os.path.exists(f"{B3}/pool/current_vt.json") else {}
    for r in rows:
        if r["src"] == "current": r["vt"], r["vm"] = cv.get(r["sid"], (None, None))
        if r["src"] == "pool": r["vt"], r["vm"] = vt.get((r["model"], r["sid"], r["T"], r["ns"], r["nw"], r["draw"]), (None, None))
    return rows
def render(r):
    if r["src"] == "current": y, sr = sf.read(f"{CUR}/best_clean/{r['sid']}.wav", dtype="float32"); return y
    k = (r["model"], r["voice"])
    if k not in render.c:
        onx = f"{S}/exports/{r['model']}_fixnoise.onnx"; onx = onx if os.path.exists(onx) else f"{B3}/exports/{r['model']}_fixnoise.onnx"; render.c[k] = Synth(onx, r["voice"])
    return render.c[k].render(r["sid"], r["T"], r["ns"], r["nw"], r["seed"])
render.c = {}
if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "score_current":
        cr = Crit3(); out = []
        for sid in json.load(open(f"{CUR}/best_clean.json")):
            y, sr = sf.read(f"{CUR}/best_clean/{sid}.wav", dtype="float32"); ph = cr.phones(y); ver, top1, _ = cr.tf5(y, sid)
            out.append({"model": "current", "voice": "vctk_p228", "sid": sid, "phones": ph, "vowel": has_vowel(ph), "target": target_heard(sid, ph), "t5": round(ver, 4), "t5top1": top1, "dur": round(Synth.dur(y), 3)})
        open(f"{B3}/pool/current_scored.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in out)); print("current scored", len(out))
    else:
        name = sys.argv[2]; a = sys.argv[3:]; excl = a[a.index("--exclude-models") + 1].split(",") if "--exclude-models" in a else ()
        only = a[a.index("--only-sids") + 1].split(",") if "--only-sids" in a else None
        import collections; by = collections.defaultdict(list)
        bans = json.load(open(f"{B3}/bans.json")) if os.path.exists(f"{B3}/bans.json") else {}   # {sid: [seed]}: takes the blind judge rejected earlier (feedback by seed only)
        for r in load_pool(excl):
            if r["src"] == "pool" and r["seed"] in bans.get(r["sid"], []): continue
            by[r["sid"]].append(r)
        OUT = f"{B3}/{name}"; os.makedirs(OUT, exist_ok=True); sel = {}
        if only and os.path.exists(f"{OUT}/selection.json"): sel = json.load(open(f"{OUT}/selection.json"))
        for sid, L in by.items():
            if only and sid not in only: continue
            best = max(L, key=key); sel[sid] = best; y = render(best)
            sf.write(f"{OUT}/{sid}.wav", y / (np.abs(y).max() + 1e-9) * 0.9 if best["src"] != "current" else y, 22050, subtype="PCM_16")
        json.dump(sel, open(f"{OUT}/selection.json", "w"), indent=1, ensure_ascii=False)
        clean = sum(1 for s in EXP if s in sel and sel[s]["target"] and not sel[s]["vowel"])
        print(name, len(sel), "sounds | consonants clean (target heard, no vowel):", clean, "/", len(EXP), "| kept current:", sum(r["src"] == "current" for r in sel.values()), "| mean tf5", round(sum(r["t5"] for r in sel.values()) / len(sel), 3))

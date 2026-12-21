"""Gauntlet S (res/cutout) stage 5: pick one cut-out per sound and write a take set in the live format.
usage (.venv-h -I): cutout_pick.py OUTNAME TAG[,TAG..] [OVERRIDES.json]   -> res/cutout/<OUTNAME>/best_clean/<sid>.wav + best_clean.json + picks.json
Env: FIX=sid,sid (sounds to re-pick freely, with MINDUR=0.2 s minimum length for held sounds); PREV=<earlier set> MARGIN=0.15 keeps the earlier set's cut unless a new one beats it by MARGIN; OTHER=0.25 cost for a non-p228 speaker; FCOST=0.12 per unit of lengthening.
Rule: target heard by the phone recogniser, no vowel next to a consonant, then highest teacher score minus a small cost for lengthening and a tail-vowel cost.
OVERRIDES: {sid: candidate id | "skip:<id>,<id>" } from judge feedback. Loudness: RMS matched to the live take of the same sound (peak capped at 0.95)."""
import os, sys, json, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cutout_lib import *
import soundfile as sf
name, tags = sys.argv[1], sys.argv[2].split(","); ov = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else {}
rows = collections.defaultdict(list); FIX = set(os.environ.get("FIX", "").split(",")); MINDUR = float(os.environ.get("MINDUR", "0.19")); MARGIN = float(os.environ.get("MARGIN", "0.15")); PREV = json.load(open(f"{C}/{os.environ['PREV']}/best_clean.json")) if os.environ.get("PREV") else {}
for t in tags:
    for l in open(f"{C}/work/scored_{t}.jsonl"): r = json.loads(l); rows[r["sid"]].append(r)
OTHER = float(os.environ.get("OTHER", "0.25")); FCOST = float(os.environ.get("FCOST", "0.12"))
def val(r):
    if "val" in r: return r["val"]
    v = (-OTHER if r.get("speaker", "p228") != "p228" else 0) + r["t5"] + 0.3 * r["p"] + (0.25 if r["heard"] else 0) - (0.5 if r["vowel"] else 0) - FCOST * max(r.get("F", 1) - 1, 0) + 0.01 * r["prior"]
    if r.get("tail_db") is not None: v -= 0.03 * max(r["tail_db"], 0)
    if r["top1"] == r["sid"]: v += 0.15
    return v
def act(y):
    a = np.where(np.abs(y) > 0.02 * np.abs(y).max())[0]; return y[a[0]:a[-1] + 1]
out = f"{C}/{name}"; os.makedirs(out + "/best_clean", exist_ok=True); best = {}; picks = {}
for sid in ALL:
    L = rows.get(sid, []); o = ov.get(sid, "")
    if o.startswith("skip:"): sk = set(o[5:].split(",")); L = [r for r in L if r["id"] not in sk and f"{r['utt']}:{r['k']}" not in sk and r["tag"] not in sk]
    elif o: L = [r for r in L if r["id"] == o]
    if not L: print("NO CANDIDATE", sid); continue
    if sid in FIX and sid not in STOPS:       # sounds the judge found too short or wrong: only cuts of a clear length
        pr = [x for x in L if x["id"] == PREV.get(sid, {}).get("cand")]; L.sort(key=val, reverse=True)
        good = lambda x: not pr or (x["t5"] >= pr[0]["t5"] - 0.1 and (x["top1"] == sid or pr[0]["top1"] != sid))     # never trade a recognised cut for a longer but worse one
        Lm = [x for x in L if x["dur"] >= MINDUR and good(x)] or [x for x in L if pr and x["dur"] >= 1.15 * pr[0]["dur"] and good(x)] or pr; L = Lm or L
    L.sort(key=val, reverse=True); r = L[0]
    if PREV.get(sid) and not o and sid not in FIX:      # Kamal approved the earlier set by ear: keep its cut unless the new one is clearly better for the critic
        pr = [x for x in L if x["id"] == PREV[sid]["cand"]]
        if pr:
            L2_ = [x for x in L if x["dur"] >= 0.9 * pr[0]["dur"]]      # never swap to a shorter (less clear) cut
            r = L2_[0] if L2_ and val(L2_[0]) - val(pr[0]) >= MARGIN else pr[0]
    y, _ = sf.read(f"{C}/cand_{r['tag']}/{sid}/{r['id']}.wav", dtype="float32")
    lf = f"{LIVE}/best_clean/{sid}.wav"
    if os.path.exists(lf):
        yl, _ = sf.read(lf, dtype="float32"); g = np.sqrt(np.mean(act(yl) ** 2)) / (np.sqrt(np.mean(act(y) ** 2)) + 1e-9); y = y * g
        if np.abs(y).max() > 0.95: y = y / np.abs(y).max() * 0.95
    sf.write(f"{out}/best_clean/{sid}.wav", y, SR, subtype="PCM_16")
    best[sid] = {"v6": None, "target_dur": round(len(act(y)) / SR, 3), "source": f"VCTK 0.92 {r.get('speaker', 'p228')} (CC BY 4.0)", "speaker": r.get("speaker", "p228"), "utt": r["utt"], "word": r["word"], "unit": r["sym"], "kind": r["kind"],
                 "src_start": r.get("cs", r.get("burst")), "src_end": r.get("ce", r.get("right")), "stretch": r.get("F", 1.0), "pitch": r.get("pitch"), "tf5": r["t5"], "phones": r["phones"], "cand": r["id"], **({"note": r["note"]} if r.get("note") else {})}
    picks[sid] = [dict(id=x["id"], val=round(val(x), 3), t5=x["t5"], top1=x["top1"], phones=x["phones"], F=x.get("F"), word=x["word"], tail=x.get("tail_db")) for x in L[:6]]
    print(("KEPT " if PREV.get(sid, {}).get("cand") == r["id"] else "NEW  ") + f"{r.get('speaker', 'p228')} {sid:18s} {str(r['word']):14s} t5 {r['t5']:.2f} top1 {r['top1']:16s} ph [{r['phones']}] F {r.get('F')} dur {best[sid]['target_dur']}  n={len(L)} ok={sum(1 for x in L if x['heard'] and not x['vowel'])}")
if "r-ure" not in best and "short-oo" in best and "schwa" in best:
    # p228 never says /ʊə/ (she says "tour" as /tɔː/): join her /ʊ/ and her /ə/ at one pitch, then give the whole a gentle fall
    def core(b): y, _ = sf.read(f"{C}/src/{b['utt']}.wav", dtype="float32"); return y[int(b["src_start"] * SR):int(b["src_end"] * SR)]
    a, b = core(best["short-oo"]), core(best["schwa"]); a2 = pstretch(a, min(0.2 / (len(a) / SR), 2.0), "keep") if len(a) / SR < 0.19 else a; b2 = pstretch(b, min(0.3 / (len(b) / SR), 2.0), "keep") if len(b) / SR < 0.28 else b
    b2 = b2 * (np.sqrt(np.mean(a2 ** 2)) / (np.sqrt(np.mean(b2 ** 2)) + 1e-9)) * 0.9
    y = xfade(a2, b2, 60); y = pad(norm(fade(y, 25, 110))); yl, _ = sf.read(f"{LIVE}/best_clean/r-ure.wav", dtype="float32"); y = y * (np.sqrt(np.mean(act(yl) ** 2)) / np.sqrt(np.mean(act(y) ** 2)))
    if np.abs(y).max() > 0.95: y = y / np.abs(y).max() * 0.95
    sf.write(f"{out}/best_clean/r-ure.wav", y, SR, subtype="PCM_16")
    best["r-ure"] = {"v6": None, "target_dur": round(len(act(y)) / SR, 3), "source": "VCTK 0.92 p228 (CC BY 4.0)", "kind": "joined short-oo + schwa", "utt": [best["short-oo"]["utt"], best["schwa"]["utt"]], "word": [best["short-oo"]["word"], best["schwa"]["word"]], "cand": "joined"}
    print("r-ure joined from", best["r-ure"]["word"])
json.dump(best, open(f"{out}/best_clean.json", "w"), indent=1, ensure_ascii=False); json.dump(picks, open(f"{out}/picks.json", "w"), indent=1, ensure_ascii=False)
print("written", len(best), "of", len(ALL))

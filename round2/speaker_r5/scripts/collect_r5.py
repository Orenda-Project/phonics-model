"""Collect clips + numbers for the round 5 review page (spark, .venv-a). Writes speaker_r5/listen_raw/<key>/<sid>.wav and res/listen_cfg.json (input of build_review_page.py).
 python collect_r5.py --tiny5 TAG [--tiny5pad TAG_PAD] --piper5 res/clips_piper_r5.jsonl --copy cp_r4=Label cp_a1x=Label ...
Reference first (human take, ReadingCraft, Chaski crowd clip if one survived the strict cut), then round 4 tiny, round 5 tiny (natural; stops also padded to 0.45 s with silence), Piper r4, Piper r5 (only sounds whose recipe changed).
Each model clip carries the OWNER's round 4 verdict for that clip where it exists, plus machine numbers. Nothing is pre-marked."""
import os, sys, json, csv, shutil, collections, argparse
R = os.path.expanduser("~/kamal/phonics-model"); D2 = f"{R}/round2"; H = f"{D2}/speaker_r5"; OUT = f"{H}/listen_raw"; RAW4 = f"{D2}/speaker_r4/listen_raw"
ap = argparse.ArgumentParser(); ap.add_argument("--tiny5", required=True); ap.add_argument("--tiny5pad"); ap.add_argument("--piper5"); ap.add_argument("--copy", nargs="*", default=[]); ap.add_argument("--round_title", default="Speaker round 5: listening and review")
a = ap.parse_args()
inv = list(csv.DictReader(open(f"{R}/inventory/en.tsv"), delimiter="\t"))
LET = {"stop-p": "p", "stop-b": "b", "stop-t": "t", "stop-d": "d", "stop-ck": "c, k, ck", "stop-g": "g", "stop-j": "j, g (gem)", "digraph-ch": "ch", "cons-w": "w", "cons-y": "y", "extra-qu": "qu", "extra-x": "x", "cons-f": "f", "cons-s": "s",
       "digraph-sh": "sh", "digraph-th-quiet": "th (thin)", "cons-v": "v", "cons-z": "z", "digraph-th-voiced": "th (this)", "digraph-zh": "zh (s in measure)", "cons-h": "h", "cons-m": "m", "cons-n": "n", "digraph-ng": "ng", "cons-l": "l", "cons-r": "r",
       "short-a": "a", "short-e": "e", "short-i": "i", "short-o": "o", "short-u": "u", "short-oo": "oo (book)", "long-a": "ai, a-e", "long-e": "ee, ea", "long-i": "igh, i-e", "long-o": "oa, o-e", "long-oo": "oo (moon)", "aw-au": "aw, au", "oi-oy": "oi, oy",
       "ow-ou": "ow, ou", "r-ar": "ar", "r-or": "or", "r-er": "er, ir, ur", "r-ear": "ear", "r-air": "air", "schwa": "a (about)", "r-ure": "ure"}

def jl(p): return [json.loads(l) for l in open(p)]
def idx(p, key): return {(r["row"], r["sid"]): r for r in jl(p)} if os.path.exists(p) else {}
M = {}; S = {}
for f in ("res/m_r4rev.jsonl", f"res/m_{a.tiny5}.jsonl", f"res/m_piper_r5.jsonl"):
    if os.path.exists(f"{H}/{f}"): M.update(idx(f"{H}/{f}", None))
for f in ("res/s_r4rev.jsonl", f"res/s_{a.tiny5}.jsonl", f"res/s_piper_r5.jsonl"):
    if os.path.exists(f"{H}/{f}"): S.update(idx(f"{H}/{f}", None))
EAR = {(r["model"], r["sid"]): r for r in json.load(open(f"{D2}/reviews/speaker_r4_review_2026-12-12.json"))["rows"]}
chaski = {}
for s in jl(f"{H}/res/s_chaski.jsonl"):
    if s["v4_top3"][0][0] == s["sid"]:
        if s["sid"] not in chaski or s["v4_p_intended"] > chaski[s["sid"]][0]: chaski[s["sid"]] = (s["v4_p_intended"], os.path.join(f"{H}/audio/chaski_crop", os.path.basename(s["id"])))
def note(row, sid, ear=None):
    bits = []; m = M.get((row, sid)); s = S.get((row, sid))
    if ear: bits.append("your round 4 verdict: " + ear["verdict"] + (" (" + ", ".join(ear["faults"]) + ")" if ear.get("faults") else ""))
    if m: bits.append(f"noise floor {m['floor_db']:.0f} dB")
    if s: bits.append(f"machine listener p={s['v4_p_intended']:.2f}, heard as {s['v4_top3'][0][0]}")
    return "; ".join(bits)
def put(key, sid, src, suffix=""):
    if not src or not os.path.exists(src): return None
    os.makedirs(f"{OUT}/{key}", exist_ok=True); d = f"{OUT}/{key}/{sid}.wav"; shutil.copyfile(src, d); return d
STOPS = {"stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"}
p5 = {(r["sid"]): r["path"] for r in jl(a.piper5)} if a.piper5 else {}
changed = {"schwa", "short-oo", "digraph-th-quiet", "cons-n"}
cfg = {"round": "r5", "title": a.round_title, "sounds": []}
for r in inv:
    sid = r["sid"]; s = {"sid": sid, "letters": LET[sid], "example": r["example"], "ipa": r["ipa_uk"], "refs": [], "models": []}
    for k, lab in (("human", "Reference (correct): human teacher take"), ("readingcraft", "Reference (correct): ReadingCraft clip")):
        d = put(k, sid, f"{RAW4}/{k}/{sid}.wav")
        if d: s["refs"].append({"key": k, "label": lab, "src": d, "note": ""})
    if sid in chaski:
        d = put("chaski", sid, chaski[sid][1])
        if d: s["refs"].append({"key": "chaski", "label": "Reference (real, crowd recording, a different speaker; noisier)", "src": d, "note": "Chaski project clip, passed a strict cut and the machine listener agreed with the label"})
    def add(key, label, src, row=None, ear=None):
        d = put(key, sid, src)
        s["models"].append({"key": key, "label": label, "src": d, "note": note(row, sid, ear) if row else ""} if d else {"key": key, "label": label, "note": ""})
    add("tiny_r4", "Round 4 tiny (Alice voice)", f"{RAW4}/new_tiny/{sid}.wav", "r4_new_tiny", EAR.get(("new_tiny", sid)))
    add("tiny_r5", "Round 5 tiny (Alice voice, natural length)", f"{H}/audio/{a.tiny5}/alice/{sid}.wav", a.tiny5)
    if a.tiny5pad and sid in STOPS: add("tiny_r5_pad", "Round 5 tiny, same sound padded with silence to 0.45 s", f"{H}/audio/{a.tiny5pad}/alice/{sid}.wav", a.tiny5pad)
    add("piper_r4", "Piper r4", f"{RAW4}/new_piper/{sid}.wav", "r4_new_piper", EAR.get(("new_piper", sid)))
    if sid in changed and sid in p5: add("piper_r5", "Piper r5 (length changed only)", p5[sid], "piper_r5")
    cfg["sounds"].append(s)
# copy-synthesis section: 8 real clips through each vocoder (the vocoder alone, no acoustic model)
PICK = ["real/rd_t001/B_1", None, None, None, None, None, None, None]
ev = jl(f"{H}/res/eval_real.jsonl"); want = [("stop-b", "human"), ("stop-t", "rc"), ("cons-s", "rc"), ("digraph-sh", "web"), ("short-a", "rc"), ("long-e", "human"), ("cons-m", "rc"), ("r-ar", "rc")]
first = True
for n, (sid, grp) in enumerate(want, 1):
    it = next((e for e in ev if e["sid"] == sid and e["grp"] == grp), None) or next(e for e in ev if e["sid"] == sid)
    d = put("copy_ref", f"copy{n:02d}", it["path"])
    c = {"sid": f"copy{n:02d}", "letters": LET[sid], "example": next(r["example"] for r in inv if r["sid"] == sid), "ipa": "", "refs": [{"key": "real", "label": "The real clip (no vocoder)", "src": d, "note": ""}], "models": []}
    if first: c["section"] = "Copy-synthesis: the vocoder alone"; c["section_note"] = "Each real clip was turned into a mel picture and a pitch track and played back through each vocoder (no acoustic model). The question: does the vocoder alone sound like the real clip? Judge only the sound quality (robotic, noise), the sound itself is always right here."; first = False
    for spec in a.copy:
        row, label = spec.split("=", 1); rows = jl(f"{H}/res/clips_{row}.jsonl"); r = next(x for x in rows if x["id"] == it["id"]); dd = put(row, f"copy{n:02d}", r["path"])
        c["models"].append({"key": row, "label": label, "src": dd, "note": ""})
    cfg["sounds"].append(c)
cfg["intro"] = ("Nobody has judged round 5 yet. Nothing is pre-marked. For each sound: the correct reference clips first (green), then round 4 tiny, round 5 tiny, Piper. Press Correct, Close or Wrong for every model clip, tick what is wrong with it "
                "(robotic, background noise, wrong sound, too long ...) and add a comment if you want. Stops come in two lengths: the natural short one and the same sound padded with silence to 0.45 s. At the end there is a short copy-synthesis section for the vocoders alone. "
                "Download my review saves a file named speaker_r5_review_<date>.json: put it in round2/reviews/.")
json.dump(cfg, open(f"{H}/res/listen_cfg.json", "w"), indent=1); print(len(cfg["sounds"]), "cards")

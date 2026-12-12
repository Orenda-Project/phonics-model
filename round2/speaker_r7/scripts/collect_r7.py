"""Collect clips for the round 7 listening page (spark .venv-a). Writes speaker_r7/listen_raw/<key>/<sid>.wav and res/listen_cfg.json (input of build_review_page.py).
 python -I collect_r7.py --r7 TAG [--r7_internal TAG] --cp_new TAG_PREFIX
Per sound (all 47), in this order: reference real clip(s) first (human teacher take, ReadingCraft clip; 'refs'), then (1) tiny round 5, (2) tiny round 7 (best size), (3) tiny round 7 on the round 6 candidate 7c (INTERNAL ONLY, ReadingCraft voice),
and for 10 sounds the copy-synthesis pair: (4) the real clip through the OLD tiny vocoder, (5) the same real clip through the NEW vocoder. Nothing is pre-marked, no machine number is shown."""
import os, sys, json, csv, shutil, argparse
R = os.path.expanduser("~/kamal/phonics-model"); D2 = f"{R}/round2"; H = f"{D2}/speaker_r7"; OUT = f"{H}/listen_raw"; RES = f"{H}/res"; RAW4 = f"{D2}/speaker_r4/listen_raw"
ap = argparse.ArgumentParser(); ap.add_argument("--r7", required=True); ap.add_argument("--r7_internal"); ap.add_argument("--cp_new", required=True, help="copy-synthesis set tag of the new vocoder, e.g. s248 -> res/clips_cs_s248_real_{human,rc}.jsonl")
ap.add_argument("--size_label", default="best size"); a = ap.parse_args()
inv = list(csv.DictReader(open(f"{R}/inventory/en.tsv"), delimiter="\t"))
LET = {"stop-p": "p", "stop-b": "b", "stop-t": "t", "stop-d": "d", "stop-ck": "c, k, ck", "stop-g": "g", "stop-j": "j, g (gem)", "digraph-ch": "ch", "cons-w": "w", "cons-y": "y", "extra-qu": "qu", "extra-x": "x", "cons-f": "f", "cons-s": "s",
       "digraph-sh": "sh", "digraph-th-quiet": "th (thin)", "cons-v": "v", "cons-z": "z", "digraph-th-voiced": "th (this)", "digraph-zh": "zh (s in measure)", "cons-h": "h", "cons-m": "m", "cons-n": "n", "digraph-ng": "ng", "cons-l": "l", "cons-r": "r",
       "short-a": "a", "short-e": "e", "short-i": "i", "short-o": "o", "short-u": "u", "short-oo": "oo (book)", "long-a": "ai, a-e", "long-e": "ee, ea", "long-i": "igh, i-e", "long-o": "oa, o-e", "long-oo": "oo (moon)", "aw-au": "aw, au", "oi-oy": "oi, oy",
       "ow-ou": "ow, ou", "r-ar": "ar", "r-or": "or", "r-er": "er, ir, ur", "r-ear": "ear", "r-air": "air", "schwa": "a (about)", "r-ure": "ure"}
COPY = ["stop-p", "stop-t", "cons-s", "cons-f", "digraph-sh", "cons-m", "cons-l", "short-a", "long-i", "short-o"]
def idx(tag):
    p = f"{RES}/clips_{tag}.jsonl"; return {json.loads(l)["sid"]: json.loads(l)["path"] for l in open(p)} if os.path.exists(p) else {}
T5 = idx("t5"); R7 = idx(a.r7); R7I = idx(a.r7_internal) if a.r7_internal else {}
CPO = {**idx("cp_real_rc"), **idx("cp_real_human")}; CPN = {**idx(f"cs_{a.cp_new}_real_rc"), **idx(f"cs_{a.cp_new}_real_human")}
RH = idx("real_human"); RC = idx("real_rc")
def put(key, sid, src):
    if not src or not os.path.exists(src): return None
    os.makedirs(f"{OUT}/{key}", exist_ok=True); d = f"{OUT}/{key}/{sid}.wav"; shutil.copyfile(src, d); return d
cfg = {"round": "r7", "title": "Speaker round 7: a better vocoder", "faults": ["robotic", "background noise"], "sounds": []}
cfg["intro"] = ("This round changes one thing: the vocoder, the part that turns the model's picture of a sound into audio. Earlier machine tests said the old tiny vocoder was the biggest loss. Nobody has listened to any clip on this page; every machine number is in RESULTS.md, none is shown here. "
                "For each of the 47 sounds: first the real recording (a person), then 1 the tiny model from round 5, 2 the tiny model from round 7 (new vocoder, " + a.size_label + "), 3 the round 7 vocoder on the round 6 candidate 7c (INTERNAL ONLY: it learned from ReadingCraft recordings, do not publish). "
                "On ten sounds there is also a pair 4 / 5: the same real recording played back through the OLD tiny vocoder (4) and through the NEW vocoder (5). If 5 sounds clearly better than 4 the new vocoder is the fix; if they sound alike it is not. "
                "For every clip press Correct, Close or Wrong for the SOUND, tick robotic and/or background noise if you hear them, and add a comment. Real recordings can be ticked too. Download my review saves speaker_r7_review_<date>.json: put it in round2/reviews/.")
for r in inv:
    sid = r["sid"]; s = {"sid": sid, "letters": LET[sid], "example": r["example"], "ipa": r["ipa_uk"], "refs": [], "models": []}
    for k, lab, src in (("human", "Reference (correct): human teacher take", f"{RAW4}/human/{sid}.wav"), ("readingcraft", "Reference (correct): ReadingCraft clip", f"{RAW4}/readingcraft/{sid}.wav")):
        d = put(k, sid, src)
        if d: s["refs"].append({"key": k, "label": lab, "src": d, "note": ""})
    def add(key, label, src, note=""):
        d = put(key, sid, src); s["models"].append({"key": key, "label": label, "src": d, "note": note} if d else {"key": key, "label": label, "note": ""})
    add("m1_t5", "1. Tiny model, round 5 (old vocoder, 4.8 MB)", T5.get(sid))
    add("m2_t7", "2. Tiny model, round 7 (new vocoder, " + a.size_label + ")", R7.get(sid))
    if R7I: add("m3_t7int", "3. Round 7 vocoder on round 6 candidate 7c (INTERNAL ONLY)", R7I.get(sid))
    if sid in COPY:
        refsrc = f"{RAW4}/human/{sid}.wav" if sid in RH else f"{RAW4}/readingcraft/{sid}.wav"
        add("m4_cp_old", "4. The real recording through the OLD tiny vocoder only", CPO.get(sid), "No acoustic model: the real clip turned into a mel picture and pitch, then audio again.")
        add("m5_cp_new", "5. The same real recording through the NEW vocoder only", CPN.get(sid), "Same step as 4 with the new vocoder.")
    cfg["sounds"].append(s)
json.dump(cfg, open(f"{RES}/listen_cfg.json", "w"), indent=1); print(len(cfg["sounds"]), "cards", sum(len(c["models"]) for c in cfg["sounds"]), "rows")

"""Collect clips for the round 8 listening page (spark .venv-a). Writes speaker_r8/listen_raw/<key>/<sid>.wav and res/listen_cfg.json (input of speaker_r4/scripts/build_review_page.py).
 python -I collect_r8.py --r8 TAG --r8_label "text" [--r8b TAG --r8b_label "text"]
Per sound (all 47), in this order: reference real clips first (human teacher take where one exists, ReadingCraft clip; internal references), then 1 tiny round 5, 2 round 7 (r5 acoustic + 13 MB student vocoder), 3 round 8 (best), optional 4 round 8 second candidate.
Nothing is pre-marked and no machine number appears on the page."""
import os, sys, json, csv, shutil, argparse
R = os.path.expanduser("~/kamal/phonics-model"); D2 = f"{R}/round2"; H = f"{D2}/speaker_r8"; OUT = f"{H}/listen_raw"; RES = f"{H}/res"; RAW4 = f"{D2}/speaker_r4/listen_raw"
ap = argparse.ArgumentParser(); ap.add_argument("--r8", required=True); ap.add_argument("--r8_label", default="tiny model, round 8"); ap.add_argument("--r8b"); ap.add_argument("--r8b_label", default="")
a = ap.parse_args(); inv = list(csv.DictReader(open(f"{R}/inventory/en.tsv"), delimiter="\t"))

import re; src = open(f"{D2}/speaker_r7/scripts/collect_r7.py").read(); LET = eval(re.search(r"LET = (\{.*?\})\n", src, re.S).group(1))
def idx(tag):
    p = f"{RES}/clips_{tag}.jsonl"; return {json.loads(l)["sid"]: json.loads(l)["path"] for l in open(p)} if os.path.exists(p) else {}
T5 = idx("t5"); R7 = idx("a5_p352"); R8 = idx(a.r8); R8B = idx(a.r8b) if a.r8b else {}
def put(key, sid, p):
    if not p or not os.path.exists(p): return None
    os.makedirs(f"{OUT}/{key}", exist_ok=True); d = f"{OUT}/{key}/{sid}.wav"; shutil.copyfile(p, d); return d
cfg = {"round": "r8", "title": "Speaker round 8: a sharper acoustic model", "faults": ["robotic", "background noise"], "sounds": []}
cfg["intro"] = ("This round changes the part before the vocoder: the acoustic model that draws the sound's picture (the mel). Machine tests said its pictures were flatter and smoother than real ones. Round 8 trains it against a picture critic (a discriminator) and, in the main candidate, trains it together with the 13 MB vocoder. "
                "Nobody has listened to any clip on this page; every machine number is in RESULTS.md and none is shown here. For each of the 47 sounds: first the real recording (a person), then 1 tiny model round 5 (old), 2 round 7 (round 5 acoustic model + new 13 MB vocoder), 3 round 8 (" + a.r8_label + ")" + (", 4 round 8 second candidate (" + a.r8b_label + ")" if a.r8b else "") + ". "
                "For every clip press Correct, Close or Wrong for the SOUND, tick robotic and/or background noise if you hear them, and add a comment. Real recordings can be ticked too. Download my review saves speaker_r8_review_<date>.json: put it in round2/reviews/. The page is private: it holds ReadingCraft and teacher recordings.")
for r in inv:
    sid = r["sid"]; s = {"sid": sid, "letters": LET[sid], "example": r["example"], "ipa": r["ipa_uk"], "refs": [], "models": []}
    for k, lab in (("human", "Reference (correct): human teacher take"), ("readingcraft", "Reference (correct): ReadingCraft clip")):
        d = put(k, sid, f"{RAW4}/{k}/{sid}.wav")
        if d: s["refs"].append({"key": k, "label": lab, "src": d, "note": ""})
    kp = f"{H}/audio/kaggle_ph/{sid}.wav"; d = put("kaggle", sid, kp)
    if d: s["refs"].append({"key": "kaggle", "label": "Reference (real human, owner heard: correct): Kaggle phoneme collection (narrow band, internal until licence checked)", "src": d, "note": ""})
    def add(key, label, p): d = put(key, sid, p); s["models"].append({"key": key, "label": label, "src": d, "note": ""} if d else {"key": key, "label": label, "note": ""})
    add("m1_r5", "1. Tiny model, round 5 (old, 4.8 MB)", T5.get(sid)); add("m2_r7", "2. Round 7 (round 5 acoustic model + 13 MB vocoder)", R7.get(sid)); add("m3_r8", "3. Round 8: " + a.r8_label, R8.get(sid))
    if R8B: add("m4_r8b", "4. Round 8 second candidate: " + a.r8b_label, R8B.get(sid))
    cfg["sounds"].append(s)
json.dump(cfg, open(f"{RES}/listen_cfg.json", "w"), indent=1); print(len(cfg["sounds"]), "cards", sum(len(c["models"]) for c in cfg["sounds"]), "rows")

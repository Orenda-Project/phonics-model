"""Collect clips for the round 9 listening page (spark .venv-a). Writes speaker_r9/listen_raw/<key>/<sid>.wav and res/listen_cfg.json (input of build_review_page.py; the r4 builder + the r5 'section' key).
 python -I collect9.py --r9 TAG --r9_label "text" [--r9i TAG --r9i_label "text"] --cs_new TAG
Per sound (all 47): reference real clips first (teacher take, ReadingCraft clip, Kaggle clip), then 1 tiny round 5, 2 round 8 public-safe, 3 round 9 public-safe, optional 4 round 9 internal.
Second block, 10 sounds: copy-synthesis pairs (real clip -> p352 student vocoder | real clip -> new BigVGAN vocoder). No machine number on the page."""
import os, sys, json, csv, shutil, argparse, re
R = os.path.expanduser("~/kamal/phonics-model"); D2 = f"{R}/round2"; H = f"{D2}/speaker_r9"; OUT = f"{H}/listen_raw"; RES = f"{H}/res"; RAW4 = f"{D2}/speaker_r4/listen_raw"; H8 = f"{D2}/speaker_r8"
ap = argparse.ArgumentParser(); ap.add_argument("--r9", required=True); ap.add_argument("--r9_label", default=""); ap.add_argument("--r9i"); ap.add_argument("--r9i_label", default=""); ap.add_argument("--cs_new", required=True); ap.add_argument("--cs_old", default="p352")
a = ap.parse_args(); inv = list(csv.DictReader(open(f"{R}/inventory/en.tsv"), delimiter="\t"))
src = open(f"{D2}/speaker_r7/scripts/collect_r7.py").read(); LET = eval(re.search(r"LET = (\{.*?\})\n", src, re.S).group(1))
def idx(p): return {json.loads(l)["sid"]: json.loads(l)["path"] for l in open(p)} if os.path.exists(p) else {}
T5 = idx(f"{H8}/res/clips_t5.jsonl"); R8 = idx(f"{H8}/res/clips_p_final.jsonl"); R9 = idx(f"{RES}/clips_{a.r9}.jsonl"); R9I = idx(f"{RES}/clips_{a.r9i}.jsonl") if a.r9i else {}
def put(key, sid, p):
    if not p or not os.path.exists(p): return None
    os.makedirs(f"{OUT}/{key}", exist_ok=True); d = f"{OUT}/{key}/{sid}.wav"; shutil.copyfile(p, d); return d
cfg = {"round": "r9", "title": "Speaker round 9: BigVGAN-base vocoder, trained jointly", "faults": ["robotic", "background noise"], "sounds": []}
cfg["intro"] = ("Round 9 swaps the 13 MB vocoder for BigVGAN base (14 M parameters, fine-tuned), kept in its own mel settings, and trains the acoustic model together with it. Nobody has listened to any clip on this page; every machine number is in RESULTS.md and none is shown here. "
                "For each of the 47 sounds: first the real recordings (a person), then 1 tiny model round 5 (old), 2 round 8 public-safe, 3 round 9 (" + a.r9_label + ")" + (", 4 round 9 internal (" + a.r9i_label + ")" if a.r9i else "") + ". "
                "Near the end, 10 sounds have a copy pair: the SAME real recording passed through the old 13 MB vocoder and through the new vocoder (this isolates the vocoder). "
                "For every clip press Correct, Close or Wrong for the SOUND, tick robotic and/or background noise if you hear them, and add a comment. Download my review saves speaker_r9_review_<date>.json: put it in round2/reviews/. The page is private: it holds ReadingCraft and teacher recordings.")
for r in inv:
    sid = r["sid"]; s = {"sid": sid, "letters": LET[sid], "example": r["example"], "ipa": r["ipa_uk"], "refs": [], "models": []}
    for k, lab in (("human", "Reference (correct): human teacher take"), ("readingcraft", "Reference (correct): ReadingCraft clip")):
        d = put(k, sid, f"{RAW4}/{k}/{sid}.wav")
        if d: s["refs"].append({"key": k, "label": lab, "src": d, "note": ""})
    d = put("kaggle", sid, f"{H8}/audio/kaggle_ph/{sid}.wav")
    if d: s["refs"].append({"key": "kaggle", "label": "Reference (real human, owner heard: correct): Kaggle phoneme collection (narrow band, internal until licence checked)", "src": d, "note": ""})
    def add(key, label, p): d = put(key, sid, p); s["models"].append({"key": key, "label": label, "src": d, "note": ""} if d else {"key": key, "label": label, "note": ""})
    add("m1_r5", "1. Tiny model, round 5 (old, 4.8 MB)", T5.get(sid)); add("m2_r8", "2. Round 8 public-safe (13 MB student vocoder, joint)", R8.get(sid)); add("m3_r9", "3. Round 9: " + a.r9_label, R9.get(sid))
    if R9I: add("m4_r9i", "4. Round 9 INTERNAL: " + a.r9i_label, R9I.get(sid))
    cfg["sounds"].append(s)
CS = ["stop-g", "digraph-zh", "digraph-ng", "cons-v", "cons-l", "digraph-th-quiet", "cons-s", "digraph-sh", "short-a", "stop-p"]
old = {}; new = {}
for st in ("real_rc", "real_human"):
    o = idx(f"{RES}/clips_cs_{a.cs_old}_{st}.jsonl"); n = idx(f"{RES}/clips_cs_{a.cs_new}_{st}.jsonl")
    for sid in o:
        if sid not in old and sid in n: old[sid] = (o[sid], st); new[sid] = (n[sid], st)
first = True
for sid in CS:
    if sid not in old: continue
    st = old[sid][1]; ref = f"{RAW4}/{'readingcraft' if st == 'real_rc' else 'human'}/{sid}.wav"; base = [x for x in cfg["sounds"] if x["sid"] == sid][0]
    c = {"sid": "cs-" + sid, "letters": base["letters"], "example": base["example"], "ipa": base["ipa"], "refs": [], "models": []}
    if first: c["section"] = "Copy pairs: the same real recording through the old vocoder and the new one"; c["section_note"] = "Isolates the vocoder. Tick Correct if the clip still sounds like the real recording, robotic if it sounds synthetic."; first = False
    d = put("cs_ref", "cs-" + sid, ref)
    if d: c["refs"].append({"key": "cs_ref", "label": "Real recording (" + ("ReadingCraft" if st == "real_rc" else "teacher") + ")", "src": d, "note": ""})
    for key, lab, p in (("cs_old", "Real recording through the old 13 MB vocoder (p352)", old[sid][0]), ("cs_new", "Real recording through the new vocoder", new[sid][0])):
        d = put(key, "cs-" + sid, p); c["models"].append({"key": key, "label": lab, "src": d, "note": ""} if d else {"key": key, "label": lab, "note": ""})
    cfg["sounds"].append(c)
json.dump(cfg, open(f"{RES}/listen_cfg.json", "w"), indent=1); print(len(cfg["sounds"]), "cards")

"""Round 7 listening page from LOCAL clips (laptop). python3 listen_local.py [P248_EVDIR]
Per sound (all 47): reference real clip(s) first, 1 tiny r5 (old vocoder, 4.8 MB), 2 tiny r7 (p352 student, 14.7 MB fp16), 3 tiny r7 small (p248, 6.7 MB fp16; only if its eval dir is given),
and for 10 sounds the copy-synthesis pair: real clip through the OLD tiny vocoder (r6 s2_real_voc) vs through the NEW vocoder (p352). Builds with speaker_r4/scripts/build_review_page.py."""
import os, sys, json, csv, subprocess
R = "/home/oye/Documents/free_work/phonics-model"; D2 = f"{R}/round2"; H = f"{D2}/speaker_r7"; SCR = "/tmp/claude-1000/s/305642130852/scratchpad/r7"; RAW4 = f"{D2}/speaker_r4/listen_raw"
EV = f"{SCR}/ev_p352"; EV2 = sys.argv[1] if len(sys.argv) > 1 else None
sys.argv = sys.argv[:1]; src = open(f"{H}/scripts/collect_r7.py").read(); LET = eval(src[src.index("LET = ") + 6: src.index("COPY = ")].strip()); COPY = eval(src[src.index("COPY = ") + 7: src.index("\ndef idx")])
inv = list(csv.DictReader(open(f"{R}/inventory/en.tsv"), delimiter="\t")); ex = lambda p: p if os.path.exists(p) else None
cfg = {"round": "r7", "title": "Speaker round 7: a better vocoder", "faults": ["robotic", "background noise"], "sounds": []}
cfg["intro"] = ("This round changes one thing: the vocoder, the part that turns the model's picture of a sound into audio. Nobody has listened to any clip on this page; the machine numbers are in RESULTS.md and none is shown here. "
 "For each of the 47 sounds: first the real recording (a person), then 1 the tiny model from round 5 (old vocoder), 2 the tiny model from round 7 (new, larger vocoder, 14.7 MB)" + (", 3 a smaller round 7 vocoder (6.7 MB)" if EV2 else "") + ". "
 "On ten sounds there is also a pair: the same real recording played back through the OLD tiny vocoder only, and through the NEW vocoder only. If the new one sounds clearly better, the new vocoder is the fix; if they sound alike it is not. "
 "For every clip press Correct, Close or Wrong for the SOUND, tick robotic and/or background noise if you hear them, and add a comment. Real recordings can be ticked too. Download my review saves speaker_r7_review_<date>.json: put it in round2/reviews/.")
for r in inv:
    sid = r["sid"]; s = {"sid": sid, "letters": LET[sid], "example": r["example"], "ipa": r["ipa_uk"], "refs": [], "models": []}
    for k, lab in (("human", "Reference (correct): human teacher take"), ("readingcraft", "Reference (correct): ReadingCraft clip")):
        p = ex(f"{RAW4}/{k}/{sid}.wav")
        if p: s["refs"].append({"key": k, "label": lab, "src": p, "note": ""})
    def add(key, label, p, note=""): s["models"].append({"key": key, "label": label, "src": p, "note": note} if p else {"key": key, "label": label, "note": ""})
    add("m1_t5", "1. Tiny model, round 5 (old vocoder, 4.8 MB)", ex(f"{EV}/t5/{sid}.wav"))
    add("m2_t7", "2. Tiny model, round 7 (new vocoder, 14.7 MB)", ex(f"{EV}/ac/{sid}.wav"))
    if EV2: add("m3_t7s", "3. Tiny model, round 7 (smaller new vocoder, 6.7 MB)", ex(f"{EV2}/ac/{sid}.wav"))
    if sid in COPY:
        pre = "human" if ex(f"{RAW4}/human/{sid}.wav") else "readingcraft"
        add("m4_cp_old", "4. The real recording through the OLD tiny vocoder only", ex(f"{D2}/speaker_r6/listen_raw/s2_real_voc/{sid}.wav"), "No acoustic model: the real clip turned into a mel picture and pitch, then audio again.")
        add("m5_cp_new", "5. The same real recording through the NEW vocoder only", ex(f"{EV}/cs/{pre}_{sid}.wav"), "Same step as 4 with the new vocoder.")
    cfg["sounds"].append(s)
os.makedirs(f"{H}/res", exist_ok=True); json.dump(cfg, open(f"{H}/res/listen_cfg.json", "w"), indent=1)
subprocess.run([sys.executable, f"{D2}/speaker_r4/scripts/build_review_page.py", f"{H}/res/listen_cfg.json", f"{H}/listen"], check=True); print(len(cfg["sounds"]), "cards")

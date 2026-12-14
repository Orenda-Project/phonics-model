"""Collect the clips for the round 6 staged listening page (spark). Writes speaker_r8/listen_raw/<key>/<sid>.wav and res/listen_cfg.json (input of build_review_page.py).
 python -I collect_r6.py [--bg TAG]       TAG = the Piper b/g retrain clip set (res/clips_<TAG>.jsonl) to show on the b and g cards
Order per sound (the owner's step list): 1 real clip, 2 same real clip through our vocoder only, 3 typical training clip, 4 that training clip through the vocoder only, 5 tiny r5, 6 Piper r5, then the candidates 7a-7h.
Nothing is pre-marked and no machine numbers are shown on the page (they are in RESULTS.md)."""
import os, sys, json, csv, shutil
R = os.path.expanduser("~/kamal/phonics-model"); H = f"{R}/round2/speaker_r8"; OUT = f"{H}/listen_raw"; RES = f"{H}/res"
bg = sys.argv[sys.argv.index("--bg") + 1] if "--bg" in sys.argv else None
inv = {r["sid"]: r for r in csv.DictReader(open(f"{R}/inventory/en.tsv"), delimiter="\t")}
LET = {"stop-p": "p", "stop-b": "b", "stop-t": "t", "stop-g": "g", "cons-s": "s", "cons-f": "f", "digraph-sh": "sh", "cons-m": "m", "cons-n": "n", "cons-l": "l", "short-a": "a", "long-i": "igh, i-e", "short-o": "o"}
SOUNDS = ["stop-p", "stop-b", "stop-g", "stop-t", "cons-s", "cons-f", "digraph-sh", "cons-m", "cons-n", "cons-l", "short-a", "long-i", "short-o"]
def idx(tag):
    p = f"{RES}/clips_{tag}.jsonl"; return {json.loads(l)["sid"]: json.loads(l)["path"] for l in open(p)} if os.path.exists(p) else {}
S = {k: idx(k) for k in ("real_human", "real_rc", "cp_real_human", "cp_real_rc", "cp_train_alice", "t5", "piper_r5", "t6real", "t6sharp", "t6realsharp", "t6jit20", "t6rsjit", "piper_n667", "piper_n40")}
if bg: S["bg"] = idx(bg)
TR = {json.loads(l)["sid"]: json.loads(l)["path"] for l in open(f"{RES}/clips_train_alice.jsonl") if json.loads(l)["typical"]}
def put(key, sid, src):
    if not src or not os.path.exists(src): return None
    os.makedirs(f"{OUT}/{key}", exist_ok=True); d = f"{OUT}/{key}/{sid}.wav"; shutil.copyfile(src, d); return d
cfg = {"round": "r6", "title": "Speaker round 6: where does it start to sound robotic?", "faults": ["robotic", "background noise"], "sounds": []}
cfg["intro"] = ("Tell me at which step it starts to sound robotic. Each card is one sound. Play the clips from 1 to 6 in order: 1 a real recording, 2 the same recording played back through our small vocoder (the part that turns a picture of the sound into audio), "
                "3 a typical clip the models learned from (a voice-converted clip, Alice voice), 4 that clip through the same vocoder, 5 our tiny model (round 5), 6 our Piper model (round 5). Then 7a to 7h are new tries. "
                "For every clip press Correct, Close or Wrong for the SOUND, and tick robotic and/or background noise if you hear them. Real recordings can be ticked too (so we know your baseline). Nothing is pre-marked. "
                "Download my review saves speaker_r8_review_<date>.json: put it in round2/reviews/.")
for sid in SOUNDS:
    h = sid in S["real_human"]; rk = "human" if h else "rc"
    card = {"sid": sid, "letters": LET[sid], "example": inv[sid]["example"], "ipa": inv[sid]["ipa_uk"], "refs": [], "models": []}
    def add(key, label, src, note=""):
        d = put(key, sid, src)
        if d: card["models"].append({"key": key, "label": label, "src": d, "note": note})
    add("s1_real", "1. Real recording (" + ("human teacher take" if h else "ReadingCraft clip") + ")", (S["real_human"] if h else S["real_rc"]).get(sid), "A real person. The model's target of quality.")
    add("s2_real_voc", "2. The same real recording through our vocoder only", (S["cp_real_human"] if h else S["cp_real_rc"]).get(sid), "Real clip turned into a mel picture and pitch, then audio again by our tiny vocoder. No acoustic model.")
    add("s3_train", "3. A typical training clip (Alice voice, voice-converted)", TR.get(sid), "What the models were taught to copy.")
    add("s4_train_voc", "4. That training clip through our vocoder only", S["cp_train_alice"].get(sid), "Same step as 2, on the training clip.")
    add("s5_tiny", "5. Tiny model, round 5 (Alice)", S["t5"].get(sid), "Acoustic model + vocoder, 4.8 MB.")
    add("s6_piper", "6. Piper model, round 5 recipe", S["piper_r5"].get(sid), "VITS, 19.5 MB, noise settings as round 5.")
    add("c7a_real_ft", "7a. Tiny trained on real recordings only (fine-tuned at low rate; ReadingCraft voice)", S["t6real"].get(sid))
    add("c7b_sharp", "7b. Tiny trained to keep the mel sharper (variance + GAN loss; Alice voice)", S["t6sharp"].get(sid))
    add("c7c_real_sharp", "7c. Tiny: real recordings only + sharper mel", S["t6realsharp"].get(sid))
    add("c7d_pitch", "7d. Tiny round 5 with natural pitch jitter added", S["t6jit20"].get(sid))
    add("c7e_real_sharp_pitch", "7e. Tiny 7c plus natural pitch jitter", S["t6rsjit"].get(sid))
    add("c7f_piper_n667", "7f. Piper with more randomness (noise 0.667 / 0.8)", S["piper_n667"].get(sid))
    add("c7g_piper_n40", "7g. Piper with some randomness (noise 0.4 / 0.5)", S["piper_n40"].get(sid))
    if bg and sid in ("stop-b", "stop-g"): add("c7h_piper_bg", "7h. Piper retrained a little with real b and g clips", S["bg"].get(sid))
    cfg["sounds"].append(card)
json.dump(cfg, open(f"{RES}/listen_cfg.json", "w"), indent=1); print(len(cfg["sounds"]), "cards", sum(len(c["models"]) for c in cfg["sounds"]), "rows")

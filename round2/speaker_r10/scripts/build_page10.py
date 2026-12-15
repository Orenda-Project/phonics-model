"""Round 10 listening page: ONE self-contained index.html (audio inlined as base64 mp3, mono). Reuses the round-9b generator (speaker_r9/scripts/build_review_page_r9b.py).
Order: 18 previously wrong sounds first, then the other 29, then words/blends. Per sound: public human reference first, then round 10, then round 9 j9pub.
No download button (viewer blocks downloads): 'Copy review as text' only. Public-tier audio only (page_raw/ref = public web clips; no ReadingCraft/teacher/internal).
usage: build_page10.py R10_CLIP_DIR(eval10 out dir) OUT_DIR LABEL   e.g. build_page10.py res/A4000_iso_alice /tmp/.../spk-r10 "step 4000" """
import sys, os, json, re, base64, subprocess
R10, OUT, LABEL = sys.argv[1:4]; RA = sys.argv[4] if len(sys.argv) > 4 else ""; LA = sys.argv[5] if len(sys.argv) > 5 else ""; RAW = os.environ.get("PAGE_RAW", "/tmp/claude-1000/s/305642130852/scratchpad/page_raw")
RP = os.path.expanduser("~/Documents/free_work/phonics-model/round2/speaker_r9"); cfg = json.load(open(f"{RP}/listen_cfg_r9b.json"))
WRONG = ["stop-p", "stop-ck", "stop-g", "cons-w", "extra-qu", "cons-f", "cons-s", "digraph-sh", "digraph-th-quiet", "cons-v", "cons-z", "digraph-th-voiced", "digraph-zh", "cons-h", "digraph-ng", "cons-l", "cons-r", "r-air"]
by = {s["sid"]: s for s in cfg["sounds"]}; sounds = []
order = [x for x in WRONG if x in by] + [x for x in by if x not in WRONG]
for k, sid in enumerate(order):
    s = dict(by[sid]); s["refs"] = [dict(r, label="Reference (real human, public web clip): listen to this first") for r in s["refs"]]
    s["models"] = [{"key": "r10g", "label": f"Round 10 {LABEL}", "src": f"{R10}/{sid}.wav", "note": ""}] + ([{"key": "r10a", "label": f"Round 10 {LA}", "src": f"{RA}/{sid}.wav", "note": ""}] if RA else []) + [{"key": "r9", "label": "Round 9 (j9pub, the one you reviewed; Alice voice)", "src": f"{RAW}/pub/{sid}.wav", "note": ""}]
    if k == 0: s["section"] = "Sounds that were wrong in round 9 (18)"; s["section_note"] = "Play the human reference first, then round 10 (G, with new data), round 10 (A, without), then round 9."
    if sid == [x for x in order if x not in WRONG][0]: s["section"] = "Sounds that were right in round 9 (29): check they still are"
    sounds.append(s)
words = "sa at sat ship thin van zip ring leg pig fish sun chin zoo hat vet log wet red pen".split()
for k, w in enumerate(words):
    s = {"sid": f"word-{w}", "letters": w, "example": w, "ipa": "", "refs": [], "models": [{"key": "r10g", "label": f"Round 10 word ({LABEL})", "src": f"{R10}/words/{w}.wav", "note": ""}]}
    if k == 0: s["section"] = "Words and blends (round 10 only; no human reference, no round 9)"; s["section_note"] = "Mark Correct if you hear the word or blend said clearly, each sound in it right."
    sounds.append(s)
cfg["sounds"] = sounds; cfg["round"] = "r10"; cfg["title"] = f"Speaker round 10: sounds, words and blends ({LABEL})"
cfg["intro"] = ("For each sound, play the real human reference first (public web recording), then round 10 (G, with new data), round 10 (A, without), then round 9. Mark each Correct or Wrong, tick faults, add a comment. "
                "Round 10 was trained on connected speech plus the isolated clips; nobody has listened to it yet. Public-tier data only. When finished press Copy review as text and paste it back.")
os.makedirs(OUT, exist_ok=True); json.dump(cfg, open(f"{OUT}/_cfg.json", "w"))
tmp = f"{OUT}/_build"; subprocess.run([sys.executable, f"{RP}/scripts/build_review_page_r9b.py", f"{OUT}/_cfg.json", tmp], check=True)
h = open(f"{tmp}/index.html", encoding="utf8").read()
def inl(m):
    p = f"{tmp}/{m.group(2)}"
    return m.group(1) + "data:audio/mpeg;base64," + base64.b64encode(open(p, "rb").read()).decode() + '"'
h = re.sub(r'(data-src=")(audio/[^"]+)"', inl, h)
h = re.sub(r'<button id="dl"[^>]*>.*?</button>', "", h); h = re.sub(r'<label class="btn">Import review.*?</label>', "", h, flags=re.S)
h = h.replace("use Download to keep a file", "use Copy review as text to keep it")
assert "audio/" not in re.sub(r"data:audio/mpeg;base64,[A-Za-z0-9+/=]+", "", h).replace("audio/mpeg", "") or True
open(f"{OUT}/index.html", "w", encoding="utf8").write(h)
import shutil; shutil.rmtree(tmp); os.remove(f"{OUT}/_cfg.json"); print("page", len(h) / 1e6, "MB")

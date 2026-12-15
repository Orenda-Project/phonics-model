"""Round 2 step 5 (optional cue S): on-screen letters. For videos with several candidates that have exactly ONE cue and a v6 opinion that does not contradict it,
download a low-resolution video-only stream (one stream, polite sleep), OCR 3 frames per candidate with easyocr, keep the frame text only when it is a bare letter / digraph / IPA
symbol (a grapheme chart or flash card), write r2/ocr/ID.json {"t0_t1": [sound ids]}, delete the video. Frame text is not stored beyond the sound ids.
usage: python r2_ocr.py [--min 5] [ids...]   (spark .venv-h; no logins, no cookies)"""
import os, sys, json, glob, subprocess, time, tempfile, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r2_lib import GR, IPAX
YT = [os.path.expanduser("~/kamal/ytenv/bin/yt-dlp"), "--js-runtimes", "deno:" + os.path.expanduser("~/kamal/bin/deno"), "--remote-components", "ejs:github"]; FF = os.path.expanduser("~/kamal/bin/ffmpeg")
mn = int(sys.argv[sys.argv.index("--min") + 1]) if "--min" in sys.argv else 5
ids = [a for a in sys.argv[1:] if not a.startswith("--") and not a.isdigit()]
os.makedirs("r2/ocr", exist_ok=True); os.makedirs("r2/video", exist_ok=True)
import easyocr
reader = None
def frame_text(vf, t, tmp):
    p = os.path.join(tmp, "f.png")
    if os.path.exists(p): os.remove(p)
    subprocess.run([FF, "-y", "-loglevel", "error", "-ss", f"{max(t, 0):.2f}", "-i", vf, "-frames:v", "1", "-vf", "scale=640:-1", p])
    if not os.path.exists(p): return []
    res = reader.readtext(p, detail=1, allowlist="abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")
    return [(t_.lower().strip(), c) for _, t_, c in res if c > 0.5 and t_.strip()]
want = ids or [os.path.basename(f)[:-5] for f in glob.glob("r2/cands/*.json")]
for vid in want:
    if os.path.exists(f"r2/ocr/{vid}.json"): continue
    d = json.load(open(f"r2/cands/{vid}.json")); sel = []
    for r in d["cands"]:
        if any(f.startswith(("word:", "letter_name")) for f in r["flags"]) or len(r["cues"]) != 1 or "v6" not in r: continue
        sid = next(iter(r["cues"].values()))[0]; pv = r["v6"]["ver"].get(sid, 0)
        if pv >= 0.30 and r["v6"]["p_nc"] < 0.5: sel.append(r)
    if len(sel) < mn: continue
    if reader is None: reader = easyocr.Reader(["en"], gpu=True, verbose=False, model_storage_directory=os.path.expanduser("~/kamal/phonics-model/hf-cache/easyocr"))
    vf = [f for f in glob.glob(f"r2/video/{vid}.*") if not f.endswith(".part")] or glob.glob(f"video/{vid}.*")
    if not vf:
        r = subprocess.run(YT + ["-f", "bv*[height<=360]/bv*[height<=480]/bv*", "--no-playlist", "-o", f"r2/video/{vid}.%(ext)s", "https://www.youtube.com/watch?v=" + vid], capture_output=True, text=True)
        vf = [f for f in glob.glob(f"r2/video/{vid}.*") if not f.endswith(".part")]
        if not vf: print(vid, "no video (refused or needs sign-in; not retried in this run)", r.stderr[-100:].replace("\n", " ")); time.sleep(20); continue
        time.sleep(8)
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for r in sel:
            seen = []
            for t in (r["t0"] + 0.03, (r["t0"] + r["t1"]) / 2, r["t1"] - 0.02): seen += [w for w, _ in frame_text(vf[0], t, tmp)]
            sids = set()
            for w in seen:
                if w in GR: sids.update(GR[w])
            if sids: out[f"{r['t0']}_{r['t1']}"] = sorted(sids)
    json.dump(out, open(f"r2/ocr/{vid}.json", "w")); print(vid, "ocr cues for", len(out), "of", len(sel), flush=True)
    for f in glob.glob(f"r2/video/{vid}.*"): os.remove(f)

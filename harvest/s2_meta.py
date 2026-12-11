"""Step 2: fetch metadata (no download) for video ids. prints id, licence, duration, channel, chapters, captions, ML-restriction flag.
usage: python s2_meta.py id1 id2 ...   (run on spark in .venv-h). Writes meta/<id>.json"""
import os, sys, json, subprocess, time, re
exe = os.path.join(os.path.dirname(sys.executable), "yt-dlp")
os.makedirs("meta", exist_ok=True)
for vid in sys.argv[1:]:
    r = subprocess.run([exe, "-j", "--skip-download", "https://www.youtube.com/watch?v=" + vid], capture_output=True, text=True)
    if not r.stdout:
        print(vid, "ERR", r.stderr[-200:].replace("\n", " ")); continue
    d = json.loads(r.stdout)
    keep = {k: d.get(k) for k in ("id", "title", "channel", "duration", "license", "description", "chapters", "upload_date")}
    keep["subs"] = sorted((d.get("subtitles") or {}).keys())[:5]
    keep["autosubs_en"] = [k for k in (d.get("automatic_captions") or {}) if k.startswith("en")][:3]
    json.dump(keep, open(f"meta/{vid}.json", "w"))
    desc = (d.get("description") or "")
    flag = bool(re.search(r"(AI|ML|machine learning|training).{0,40}(not|prohibit|forbid)|(not|no).{0,40}(AI|machine learning).{0,20}train", desc, re.I))
    print(vid, "|", d.get("license"), "|", d.get("duration"), "|", d.get("channel"), "| chapters", len(d.get("chapters") or []), "| subs", keep["subs"], "| MLflag", flag, "| desc", len(desc))
    time.sleep(3)

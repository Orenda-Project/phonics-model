"""Step 3b: low-resolution video (<= 240p) for sources where on-screen text is used as a label cue; frames are cut later with ffmpeg.
usage: python s3b_frames.py ID ...  (needs sources.csv row; polite sleeps)"""
import os, sys, csv, subprocess, time
exe = os.path.join(os.path.dirname(sys.executable), "yt-dlp")
rows = {r["id"]: r for r in csv.DictReader(open("sources.csv"))}
os.makedirs("video", exist_ok=True)
for vid in sys.argv[1:]:
    assert vid in rows
    if any(f.startswith(vid + ".") for f in os.listdir("video")): continue
    r = subprocess.run([exe, "-f", "bv*[height<=360]/bv*[height<=480]/worst", "--no-playlist", "-o", f"video/{vid}.%(ext)s", rows[vid]["url"]], capture_output=True, text=True)
    print(vid, "ok" if any(f.startswith(vid + ".") for f in os.listdir("video")) else "FAIL " + r.stderr[-150:].replace("\n", " "), flush=True); time.sleep(8)

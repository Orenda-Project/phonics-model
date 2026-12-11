"""Step 1: search YouTube via yt-dlp, print candidate metadata (no download). Run on spark in .venv-h.
usage: python s1_search.py "query" [n]"""
import os, sys, json, subprocess, time
q, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 8
r = subprocess.run([os.path.join(os.path.dirname(sys.executable), "yt-dlp"), "--flat-playlist", "-j", f"ytsearch{n}:{q}"], capture_output=True, text=True)
for l in r.stdout.splitlines():
    d = json.loads(l)
    print(d["id"], int(d.get("duration") or 0), "|", d.get("channel"), "|", d.get("title"))
if not r.stdout: print(r.stderr[-500:])

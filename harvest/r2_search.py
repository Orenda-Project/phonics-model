"""Round 2 step 1: flat YouTube search for every query, two tiers. cc = YouTube's Creative Commons filter (sp=EgIwAQ%3D%3D); research = unfiltered.
Writes r2/search.jsonl (id, title, duration, channel, query, sid hint, tier_hint). Polite: one request at a time, 2.5 s sleep, stops on repeated refusals.
usage: python r2_search.py [--n 12] [--tiers cc,research]   (spark; yt-dlp from ~/kamal/ytenv)"""
import os, sys, json, subprocess, time, urllib.parse, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from r2_queries import queries
ap = argparse.ArgumentParser(); ap.add_argument("--n", type=int, default=12); ap.add_argument("--tiers", default="cc,research"); a = ap.parse_args()
YT = os.path.expanduser("~/kamal/ytenv/bin/yt-dlp"); os.makedirs("r2", exist_ok=True)
done = set()
if os.path.exists("r2/search.jsonl"):
    for l in open("r2/search.jsonl"): d = json.loads(l); done.add((d["query"], d["tier_hint"]))
fails = 0
for o in queries():
    for tier in a.tiers.split(","):
        if (o["q"], tier) in done: continue
        url = "https://www.youtube.com/results?search_query=" + urllib.parse.quote_plus(o["q"]) + ("&sp=EgIwAQ%253D%253D" if tier == "cc" else "")
        r = subprocess.run([YT, "--flat-playlist", "-j", "--playlist-end", str(a.n), url], capture_output=True, text=True)
        rows = []
        for l in r.stdout.splitlines():
            try: d = json.loads(l)
            except Exception: continue
            rows.append(dict(id=d["id"], title=d.get("title"), duration=d.get("duration"), channel=d.get("channel") or d.get("uploader"), query=o["q"], sid=o["sid"], kind=o["kind"], weak=o["weak"], tier_hint=tier))
        if not rows and ("429" in r.stderr or "Sign in" in r.stderr or "bot" in r.stderr.lower()):
            fails += 1; print("refused:", r.stderr[-200:].replace("\n", " "), flush=True)
            if fails >= 3: print("STOP: site refusing, not hammering"); sys.exit(2)
            time.sleep(60); continue
        fails = 0
        with open("r2/search.jsonl", "a") as f:
            if not rows: f.write(json.dumps(dict(id=None, query=o["q"], tier_hint=tier)) + "\n")
            for x in rows: f.write(json.dumps(x) + "\n")
        time.sleep(2.5)
print("SEARCH_DONE")

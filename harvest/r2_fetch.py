"""Round 2 step 2: choose videos from r2/search.jsonl, fetch metadata + captions (json3), then audio only. One stream, polite sleeps, stops if refused.
No logins, no cookies; a video that needs sign-in or is age-gated is skipped and recorded.
usage:
  python r2_fetch.py pick  [--max-research 170]   -> r2/pick.jsonl (ids worth fetching, ranked)
  python r2_fetch.py meta  [ids...]               -> r2/raw/ID.info.json + captions, r2/meta.jsonl (slim record, licence, tier)
  python r2_fetch.py audio [ids...]               -> r2/audio/ID.wav (22050 Hz mono) for videos whose meta says ok
  python r2_fetch.py old                          -> meta+captions only for the round-1 sources (their audio is already in audio/)"""
import os, sys, json, re, csv, subprocess, time, glob, collections
YT = [os.path.expanduser("~/kamal/ytenv/bin/yt-dlp"), "--js-runtimes", "deno:" + os.path.expanduser("~/kamal/bin/deno"), "--remote-components", "ejs:github"]; FF = os.path.expanduser("~/kamal/bin/ffmpeg")
for d in ("r2/raw", "r2/audio"): os.makedirs(d, exist_ok=True)
REL = re.compile(r"phon|sound|pronunc|alphabet|letter|ipa\b|vowel|consonant|digraph|jolly|rwi\b|read write|speed sounds|satpin|phase|blend|syllab|speech|articulat|mouth|phoneme|abc|schwa|pure", re.I)
BAD = re.compile(r"\bsong\b.*\b(kids|nursery)\b|nursery rhyme|cocomelon|baby shark|asmr|reaction|minecraft|roblox|\bmusic video\b|lyrics|karaoke|full movie|podcast", re.I)
def slim(info, tier_hint=None):
    lic = (info.get("license") or "").strip()
    cc = "creative commons" in lic.lower()
    subs = sorted((info.get("subtitles") or {}).keys()); auto = sorted(k for k in (info.get("automatic_captions") or {}) if k.startswith("en"))
    return dict(id=info["id"], title=info.get("title"), channel=info.get("channel") or info.get("uploader"), duration=info.get("duration"), license=lic or "standard (none shown)",
                tier="cc" if cc else "research", chapters=[[c["start_time"], c["end_time"], c["title"]] for c in (info.get("chapters") or [])],
                description=(info.get("description") or "")[:4000], upload_date=info.get("upload_date"), age_limit=info.get("age_limit"),
                subs=[k for k in subs if k.startswith("en")], autosubs=auto[:2], tags=(info.get("tags") or [])[:15], availability=info.get("availability"))
def run(cmd): return subprocess.run(cmd, capture_output=True, text=True)
def refused(err): return any(k in err for k in ("HTTP Error 429", "Too Many Requests", "confirm you", "not a bot"))
def cmd_pick():
    mx = int(sys.argv[sys.argv.index("--max-research") + 1]) if "--max-research" in sys.argv else 170
    rows = [json.loads(l) for l in open("r2/search.jsonl")]; by = {}
    for r in rows:
        if not r.get("id"): continue
        b = by.setdefault(r["id"], dict(id=r["id"], title=r["title"], duration=r["duration"], channel=r["channel"], tiers=set(), sids=collections.Counter(), hits=0, weak=0))
        b["tiers"].add(r["tier_hint"]); b["hits"] += 1; b["weak"] += bool(r.get("weak"))
        if r.get("sid"): b["sids"][r["sid"]] += 1
    old = {r["id"] for r in csv.DictReader(open("sources.csv"))}
    out = []
    for b in by.values():
        d = b["duration"] or 0; t = b["title"] or ""
        if b["id"] in old or d < 15 or d > 1800 or BAD.search(t) or not REL.search(t): continue
        b["score"] = b["hits"] + 2 * b["weak"] + (6 if "cc" in b["tiers"] else 0); out.append(b)
    mc = int(sys.argv[sys.argv.index("--max-cc") + 1]) if "--max-cc" in sys.argv else 230
    done = {json.loads(l)["id"] for l in open("r2/meta.jsonl")} if os.path.exists("r2/meta.jsonl") else set()
    out = [b for b in out if b["id"] not in done]
    cc = sorted([b for b in out if "cc" in b["tiers"]], key=lambda b: -b["score"])[:mc]
    rs = sorted([b for b in out if "cc" not in b["tiers"]], key=lambda b: -b["score"])[:mx]
    with open("r2/pick.jsonl", "w") as f:
        for b in cc + rs: b["tiers"] = sorted(b["tiers"]); b["sids"] = dict(b["sids"]); f.write(json.dumps(b) + "\n")
    print("picked", len(cc), "from the CC search +", len(rs), "standard-licence; of", len(by), "distinct videos found")
def cmd_meta(ids, sleep=3.0):
    done = {json.loads(l)["id"] for l in open("r2/meta.jsonl")} if os.path.exists("r2/meta.jsonl") else set(); fails = 0
    for vid in ids:
        if vid in done: continue
        r = run(YT + ["--skip-download", "--write-info-json", "--write-subs", "--write-auto-subs", "--sub-langs", "en.*,en", "--sub-format", "json3", "--no-playlist",
                 "-o", f"r2/raw/%(id)s", "https://www.youtube.com/watch?v=" + vid])
        p = f"r2/raw/{vid}.info.json"
        if not os.path.exists(p):
            e = r.stderr[-300:].replace("\n", " ")
            if refused(r.stderr):
                fails += 1; print(vid, "REFUSED", e, flush=True)
                if fails >= 3: print("STOP: site refusing, not hammering"); sys.exit(2)
                time.sleep(90); continue
            rec = dict(id=vid, skipped=("signin_or_age" if "Sign in" in r.stderr or "age" in r.stderr.lower() else "unavailable"), err=e[:160])
            open("r2/meta.jsonl", "a").write(json.dumps(rec) + "\n"); print(vid, rec["skipped"], flush=True); time.sleep(sleep); continue
        fails = 0
        rec = slim(json.load(open(p))); open("r2/meta.jsonl", "a").write(json.dumps(rec) + "\n")
        os.remove(p)  # the raw info json is large; the slim record is kept in meta.jsonl
        print(vid, rec["tier"], rec["license"][:30], rec["duration"], "chap", len(rec["chapters"]), "subs", rec["subs"], rec["autosubs"], flush=True); time.sleep(sleep)
def cmd_one(ids, sleep=4.0):
    """metadata + captions + audio in ONE yt-dlp call per video (halves the requests). Skips (records) videos that need sign-in; a refusal is retried on the next run, never hammered."""
    done = {json.loads(l)["id"] for l in open("r2/meta.jsonl")} if os.path.exists("r2/meta.jsonl") else set(); fails = 0
    for vid in ids:
        if vid in done and os.path.exists(f"r2/audio/{vid}.wav"): continue
        r = run(YT + ["-f", "bestaudio", "--write-info-json", "--write-subs", "--write-auto-subs", "--sub-langs", "en.*,en", "--sub-format", "json3", "--no-playlist",
                      "-o", "r2/audio/%(id)s.%(ext)s", "-o", "infojson:r2/raw/%(id)s", "-o", "subtitle:r2/raw/%(id)s", "https://www.youtube.com/watch?v=" + vid])
        p = f"r2/raw/{vid}.info.json"; fs = [f for f in os.listdir("r2/audio") if f.startswith(vid + ".") and not f.endswith((".wav", ".part"))]
        if not os.path.exists(p) or not fs:
            e = r.stderr[-300:].replace("\n", " ")
            fails += 1; print(vid, "REFUSED/FAIL", e[-120:], flush=True)
            for f in fs: os.remove(f"r2/audio/{f}")
            if fails >= 6: print("STOP: site refusing 6 times in a row, not hammering"); sys.exit(2)
            time.sleep(60); continue
        fails = 0; rec = slim(json.load(open(p))); os.remove(p)
        if vid not in done: open("r2/meta.jsonl", "a").write(json.dumps(rec) + "\n")
        run([FF, "-y", "-loglevel", "error", "-i", f"r2/audio/{fs[0]}", "-ac", "1", "-ar", "22050", f"r2/audio/{vid}.wav"]); os.remove(f"r2/audio/{fs[0]}")
        print(vid, rec["tier"], rec["license"][:28], rec["duration"], "chap", len(rec["chapters"]), "subs", rec["subs"], rec["autosubs"], "audio ok", flush=True); time.sleep(sleep)
def cmd_audio(ids, sleep=6.0):
    meta = {}
    for l in open("r2/meta.jsonl"):
        d = json.loads(l); meta[d["id"]] = d
    fails = 0
    for vid in ids:
        if os.path.exists(f"r2/audio/{vid}.wav") or vid not in meta or meta[vid].get("skipped"): continue
        r = run(YT + ["-f", "bestaudio", "--no-playlist", "-o", f"r2/audio/{vid}.%(ext)s", "https://www.youtube.com/watch?v=" + vid])
        fs = [f for f in os.listdir("r2/audio") if f.startswith(vid + ".") and not f.endswith((".wav", ".part"))]
        if not fs:
            print(vid, "FAIL", r.stderr[-200:].replace("\n", " "), flush=True)
            if refused(r.stderr):
                fails += 1
                if fails >= 3: print("STOP: site refusing, not hammering"); sys.exit(2)
                time.sleep(90)
            continue
        fails = 0
        run([FF, "-y", "-loglevel", "error", "-i", f"r2/audio/{fs[0]}", "-ac", "1", "-ar", "22050", f"r2/audio/{vid}.wav"]); os.remove(f"r2/audio/{fs[0]}")
        print(vid, "audio ok", flush=True); time.sleep(sleep)
if __name__ == "__main__":
    c = sys.argv[1]; ids = [a for a in sys.argv[2:] if not a.startswith("--")]
    if c == "pick": cmd_pick()
    elif c == "old": cmd_meta([r["id"] for r in csv.DictReader(open("sources.csv"))])
    elif c == "one":
        if not ids: ids = [json.loads(l)["id"] for l in open("r2/pick.jsonl")]
        cmd_one(ids)
    elif c == "both":  # metadata first, then audio only when the video is available and not too long (<= 25 min); one stream, sleeps between
        if not ids: ids = [json.loads(l)["id"] for l in open("r2/pick.jsonl")]
        for v in ids:
            cmd_meta([v], 4.0)
            m = {json.loads(l)["id"]: json.loads(l) for l in open("r2/meta.jsonl")}.get(v)
            if m and not m.get("skipped") and (m.get("duration") or 0) <= 1500 and (m.get("age_limit") or 0) < 18: cmd_audio([v], 5.0)
    elif c in ("meta", "audio"):
        if not ids: ids = [json.loads(l)["id"] for l in open("r2/pick.jsonl")]
        (cmd_meta if c == "meta" else cmd_audio)(ids)

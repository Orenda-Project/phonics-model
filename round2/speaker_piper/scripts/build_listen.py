"""Build listen/index.html locally. usage: build_listen.py BEST_NAME   (needs spark files fetched into _tmp/listen_src/{real,r1,r2}/{sid}.wav)
Real clips: website clips only (Read Naturally / Wikimedia held-out clips), never reference-course audio. All made equally loud (ffmpeg loudnorm -20 LUFS)."""
import os, sys, csv, subprocess, html, shutil
H = os.path.expanduser("~/Documents/free_work/phonics-model"); SP = f"{H}/round2/speaker_piper"; SRC = f"{SP}/_tmp/listen_src"
inv = list(csv.DictReader(open(f"{H}/inventory/en.tsv"), delimiter="\t"))
os.makedirs(f"{SP}/listen/audio", exist_ok=True)
def norm(i, o):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", i, "-af", "loudnorm=I=-20:TP=-2:LRA=7,apad=pad_dur=0.1", "-ar", "22050", "-ac", "1", o], check=True)
rows = []
for r in inv:
    sid = r["sid"]; ipa = r["ipa_uk"]; ex = r["example"]; cells = []
    for tag, label in (("real", "Real clip (website)"), ("r1", "Round 1"), ("r2", "Round 2 best")):
        f = f"{SRC}/{tag}/{sid}.wav"
        if os.path.exists(f): norm(f, f"{SP}/listen/audio/{tag}_{sid}.wav"); cells.append(f'<td><button class="p" data-src="audio/{tag}_{sid}.wav" aria-label="Play {html.escape(label)} for {html.escape(sid)}">&#9654; {html.escape(label)}</button></td>')
        else: cells.append("<td>missing</td>")
    rows.append(f'<tr><th scope="row"><span class="s">{html.escape(sid)}</span><br>should say /{html.escape(ipa)}/ as in {html.escape(ex)}</th>{"".join(cells)}</tr>')
page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Small Piper speaker, round 2: listen</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;margin:16px;color:#1b1b1b;background:#fff}}h1{{font-size:1.3rem}}table{{border-collapse:collapse;width:100%}}th,td{{border-bottom:1px solid #ccc;padding:8px;text-align:left;vertical-align:middle}}
.s{{font-weight:700}}button.p{{min-height:44px;min-width:44px;padding:8px 14px;font:inherit;border:2px solid #234;border-radius:8px;background:#f3f6fa;cursor:pointer}}button.p:focus-visible{{outline:4px solid #c60;outline-offset:2px}}button.p.on{{background:#cde}}</style></head><body>
<h1>Small Piper speaker, round 2</h1><p>Nobody has listened to these yet. Each row: the real website clip, round 1 as you heard it, and the best round 2 output. All are the same loudness. Tell us which sounds are wrong, noisy or different from the real clip.</p>
<table><tbody>{''.join(rows)}</tbody></table><audio id="a"></audio>
<script>const a=document.getElementById('a');let cur=null;document.querySelectorAll('button.p').forEach(b=>b.addEventListener('click',()=>{{if(cur)cur.classList.remove('on');a.src=b.dataset.src;a.play();b.classList.add('on');cur=b}}));a.addEventListener('ended',()=>{{if(cur)cur.classList.remove('on')}})</script></body></html>"""
open(f"{SP}/listen/index.html", "w").write(page); print("rows", len(rows))

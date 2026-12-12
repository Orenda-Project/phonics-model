"""Crosstest step 4 (local): build listen/index.html. Needs listen/raw/{clips/real/..., piper_r2b_int8, tiny_alice} (fetched from spark) and scores.jsonl.
Reference = one T1 website clip per sound (fixed rule: first by id, a non-SoundScript clip preferred). All clips loudness-normalised (-20 LUFS) for playback only; verdicts are on the unnormalised clips."""
import os, json, csv, html, subprocess, collections
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); LD = f"{H}/listen"; os.makedirs(f"{LD}/audio", exist_ok=True)
inv = list(csv.DictReader(open(f"{H}/../../inventory/en.tsv"), delimiter="\t")); TH = json.load(open(f"{H}/thresholds.json"))["v4_classifier"]["10"]
S = {(r["row"], r["id"] if r["row"] == "real_T1" else r["sid"]): r for r in map(json.loads, open(f"{H}/scores.jsonl"))}
ref = json.load(open(f"{LD}/ref_choice.json"))
def norm(i, o): subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", i, "-af", "loudnorm=I=-20:TP=-2:LRA=7,apad=pad_dur=0.1", "-ar", "22050", "-ac", "1", o], check=True)
def cell(tag, label, src, r, sid):
    out = f"audio/{tag}_{sid}.wav"; norm(src, f"{LD}/{out}")
    t = r["v4_top3"]; ok = r["v4_p_intended"] > TH; top = t[0][0] == sid
    heard = f'heard as <b>{html.escape(t[0][0])}</b> ({t[0][1]:.2f})'
    cls = "ok" if top else ("mid" if sid in [x[0] for x in t] else "bad")
    mark = "right" if top else ("in top 3" if sid in [x[0] for x in t] else "wrong")
    return (f'<td class="{cls}"><button class="p" data-src="{out}" aria-label="Play {html.escape(label)} for {html.escape(sid)}">&#9654; {html.escape(label)}</button>'
            f'<div class="v"><b>{mark}</b>: p(intended) {r["v4_p_intended"]:.2f}, {heard}; {"accepted" if ok else "not sure"} at 10%</div></td>')
rows = []
for r in inv:
    sid = r["sid"]; cid = ref[sid]; cells = []
    for tag, label, src, key in (("real", "Real (website)", f"{LD}/raw/clips/{cid}.wav", ("real_T1", cid)), ("piper", "Piper r2b", f"{LD}/raw/piper_r2b_int8/{sid}.wav", ("piper_r2b_int8", sid)), ("tiny", "Tiny r3 (Alice)", f"{LD}/raw/tiny_alice/{sid}.wav", ("tiny_alice", sid))):
        cells.append(cell(tag, label, src, S[key], sid))
    rows.append(f'<tr><th scope="row"><span class="s">{html.escape(sid)}</span><br>/{html.escape(r["ipa_uk"])}/ as in {html.escape(r["example"])}</th>{"".join(cells)}</tr>')
page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Crosstest: Piper r2b vs tiny r3</title>
<style>body{{font:16px/1.5 system-ui,sans-serif;margin:16px;color:#1b1b1b;background:#fff}}h1{{font-size:1.3rem}}table{{border-collapse:collapse;width:100%}}th,td{{border-bottom:1px solid #ccc;padding:8px;text-align:left;vertical-align:top}}
.s{{font-weight:700}}button.p{{min-height:44px;min-width:44px;padding:8px 14px;font:inherit;border:2px solid #234;border-radius:8px;background:#f3f6fa;cursor:pointer}}button.p:focus-visible{{outline:4px solid #c60;outline-offset:2px}}button.p.on{{background:#dbe8ff}}
.v{{font-size:.85rem;margin-top:4px}}td.ok .v b{{color:#145a14}}td.mid .v b{{color:#6b4e00}}td.bad .v b{{color:#8a1111}}</style></head><body>
<h1>Crosstest: Piper r2b (int8) vs tiny r3 (Alice voice)</h1>
<p>Nobody has listened to these. The verdict under each clip is the machine listener (v4, about 51% top-1 on real unseen speakers; 64% without the SoundScript source). A wrong verdict can be the listener's fault, not the clip's. Use your ears. Verdict words are also written out, not only colour. Real clips are one held-out website clip per sound (the listener never trained on them). Playback is loudness-matched; verdicts use the original files. Internal research only.</p>
<table><tbody>{''.join(rows)}</tbody></table><audio id="a"></audio>
<script>const a=document.getElementById('a');let cur=null;document.querySelectorAll('button.p').forEach(b=>b.addEventListener('click',()=>{{if(cur)cur.classList.remove('on');a.src=b.dataset.src;a.play();b.classList.add('on');cur=b;}}));a.addEventListener('ended',()=>{{if(cur)cur.classList.remove('on');}});</script></body></html>"""
open(f"{LD}/index.html", "w").write(page); print("rows", len(rows), "audio files", len(os.listdir(f"{LD}/audio")))

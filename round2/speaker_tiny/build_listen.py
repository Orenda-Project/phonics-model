"""Local listening page. Inputs: listen/src/<tag>/ (copied from spark out/<tag>) and the round-1 Piper wavs.
 python build_listen.py TAG VOICE2   -> listen/index.html + loudness-normalised wavs in listen/wav/ (ffmpeg loudnorm, -20 LUFS)"""
import sys, os, csv, glob, shutil, subprocess, html, json
tag, v2 = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "emma")
here = os.path.dirname(os.path.abspath(__file__)); src = f"{here}/listen/src/{tag}"; wav = f"{here}/listen/wav"; os.makedirs(wav, exist_ok=True)
res = json.load(open(f"{here}/out/{tag}/results.json"))["rows"]
inv = list(csv.DictReader(open(f"{here}/../../inventory/en.tsv"), delimiter="\t"))
def norm(i, o):
    if not os.path.exists(i): return False
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", i, "-af", "loudnorm=I=-20:TP=-2:LRA=7", "-ar", "22050", "-ac", "1", o], check=True); return True
real = {}
for r in res:
    if r["set"] == "real_val" and (r["sid"] not in real or r["voice"] == "wh_r001"): real[r["sid"]] = r   # website voices only (T1)
tiny = lambda v, s: f"val_{v}__" + real[s]["name"].replace("/", "_") + ".wav" if s in real else None
rows = []
r2 = f"{here}/listen/src/final2"
for r in inv:
    s = r["sid"]; cells = []
    for label, d, path in (("Real clip", r2, real.get(s) and os.path.basename(real[s]["path"])), ("Round 1 Piper", r2, f"piper_{s}.wav"),
                           ("Round 2 tiny, Alice-style", r2, tiny("alice", s)), ("Round 3 tiny, Alice-style", src, tiny("alice", s)), (f"Round 3 tiny, {v2}", src, tiny(v2, s))):
        out = f"{wav}/{s}__{label.replace(',', '').replace(' ', '_').replace('-', '_').lower()}.wav"
        ok = path and norm(f"{d}/{path}", out)
        cells.append((label, os.path.basename(out) if ok else None))
    rows.append((s, r["ipa_uk"], r["example"], cells))
h = ['<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Tiny speaker: listening page</title><style>',
     'body{font:16px/1.5 system-ui,sans-serif;margin:24px auto;max-width:980px;padding:0 16px;color:#1b1f24}h1{font-size:1.4rem}p.note{color:#444}',
     'table{border-collapse:collapse;width:100%}td,th{border-bottom:1px solid #ccc;padding:8px 6px;text-align:left;vertical-align:middle}',
     'button{min-height:44px;min-width:44px;padding:8px 14px;font:inherit;border:2px solid #1b4f8a;background:#fff;color:#1b4f8a;border-radius:8px;cursor:pointer}',
     'button:hover{background:#e8f0fa}button:focus-visible{outline:3px solid #b35c00;outline-offset:2px}button[aria-pressed=true]{background:#1b4f8a;color:#fff}',
     'th{font-weight:600}.snd{font-weight:600;white-space:nowrap}</style></head><body><h1>Tiny speaker: what does each version say?</h1>',
     '<p class="note">Internal research page. Nobody has listened to the tiny model yet, so no sound is marked correct. All clips are made equally loud. Real clips come from website or teacher sources only.</p>',
     '<table><thead><tr><th>Sound</th><th>Real clip</th><th>Round 1 Piper</th><th>Round 2 tiny, Alice-style</th><th>Round 3 tiny, Alice-style</th><th>Round 3 tiny, voice 2</th></tr></thead><tbody>']
for s, ipa, ex, cells in rows:
    h.append(f'<tr><td class="snd">{html.escape(ipa)}: should say /{html.escape(ipa)}/ as in {html.escape(ex)}</td>')
    for label, f in cells:
        h.append(f'<td>{"<button type=button data-src=\"wav/" + f + "\" aria-label=\"Play " + html.escape(label) + " for " + html.escape(ipa) + "\">Play</button>" if f else "none"}</td>')
    h.append("</tr>")
h.append('</tbody></table><script>let cur=null,btn=null;document.querySelectorAll("button[data-src]").forEach(b=>b.addEventListener("click",()=>{if(cur){cur.pause();btn.setAttribute("aria-pressed","false")}cur=new Audio(b.dataset.src);btn=b;b.setAttribute("aria-pressed","true");cur.onended=()=>b.setAttribute("aria-pressed","false");cur.play()}))</script></body></html>')
open(f"{here}/listen/index.html", "w").write("\n".join(h)); print("rows", len(rows))

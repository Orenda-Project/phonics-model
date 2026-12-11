"""Listening page for 10 sounds: the real source clip + every kept voice. Run on spark (.venv-a) after decide.py; then copy listen/ to the local repo.
Only website or human-teacher sources are used on the page, never reference-course (readingcraft) audio. Copies are level-matched (active RMS -22 dBFS, peak <= 0.95)."""
import os, json, collections, shutil, html
import numpy as np, soundfile as sf
V = os.path.expanduser("~/kamal/phonics-model/round2/voices"); R = os.path.expanduser("~/kamal/phonics-model")
L = V + "/listen"; shutil.rmtree(L, ignore_errors=True); os.makedirs(L + "/audio")
man = [json.loads(l) for l in open(V + "/manifest.jsonl")]; VO = json.load(open(V + "/refs/voices.json"))
SRC = {r["src"]: r for r in map(json.loads, open(V + "/work/sources.jsonl"))}
SOUNDS = [("cons-s", "s", "sun"), ("cons-f", "f", "fan"), ("cons-v", "v", "van"), ("cons-z", "z", "zip"), ("digraph-sh", "sh", "ship"), ("cons-m", "m", "mat"),
          ("stop-p", "p", "pig"), ("stop-t", "t", "tap"), ("short-a", "short a", "cat"), ("long-e", "long e", "seed")]
def level(y):
    e = np.sqrt(np.convolve(y ** 2, np.ones(441) / 441, "same")); a = y[e > e.max() * 0.1] if (e > e.max() * 0.1).any() else y
    g = 10 ** (-22 / 20) / (np.sqrt((a ** 2).mean()) + 1e-9); y = y * g; pk = np.abs(y).max()
    return y if pk <= 0.95 else y * (0.95 / pk)
rows = []
for sid, lab, ex in SOUNDS:
    by = collections.defaultdict(dict)
    for m in man:
        if m["sid"] == sid and not m["restricted"] and m["source_clip_id"] in SRC: by[m["source_clip_id"]][m["voice"]] = m
    if not by: print("no non-restricted source with kept clips for", sid); continue
    # prefer the source with the most kept voices; ties -> train split, human teacher/website order
    best = max(by, key=lambda s: (len(by[s]), SRC[s]["split"] == "train", s))
    s = SRC[best]; items = []
    y, sr = sf.read(f"{R}/round2/data/{s['src_path']}", dtype="float32"); y = y if y.ndim == 1 else y.mean(1)
    fn = f"{sid}_src.wav"; sf.write(f"{L}/audio/{fn}", level(y), sr, subtype="PCM_16"); items.append(("Real clip (source)", fn, "src"))
    for v in VO:
        if v["voice"] in by[best]:
            y, sr = sf.read(f"{V}/{by[best][v['voice']]['path']}", dtype="float32"); fn = f"{sid}_{v['voice']}.wav"; sf.write(f"{L}/audio/{fn}", level(y), sr, subtype="PCM_16")
            items.append((v["label"].split(" (")[0], fn, v["voice"]))
    rows.append((sid, lab, ex, s["collection"], len(items) - 1, items))
H = ["""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Voice multiplier: listening page</title>
<style>
:root{--ink:#1d2430;--mute:#515b6b;--line:#cfd6e0;--bg:#f7f8fa;--card:#fff;--acc:#1f5fbf;--acc2:#0f3d82}
*{box-sizing:border-box}body{margin:0;font:16px/1.5 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--ink);background:var(--bg)}
main{max-width:1100px;margin:0 auto;padding:24px 16px 64px}h1{font-size:1.5rem;margin:0 0 8px}p{margin:0 0 12px;max-width:68ch}.note{color:var(--mute)}
section{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px;margin:16px 0}
h2{font-size:1.15rem;margin:0 0 4px}h2 small{font-weight:400;color:var(--mute)}
.row{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}
button{min-height:44px;min-width:44px;padding:8px 14px;border:1px solid var(--acc);border-radius:8px;background:#fff;color:var(--acc2);font:inherit;cursor:pointer}
button.src{background:var(--acc2);color:#fff;border-color:var(--acc2)}
button:hover{background:#e8f0fc}button.src:hover{background:#0b2f66}
button:focus-visible{outline:3px solid #ffb703;outline-offset:2px}
button[aria-pressed=true]{background:var(--acc);color:#fff}
</style></head><body><main>
<h1>One real clip, many voices</h1>
<p>Each row is one sound. The dark button is the real clip. The other buttons are the same clip with the voice changed by speech-to-speech conversion; the pronunciation should be the real clip's, only the voice differs.</p>
<p class="note">Nobody has listened to these yet, so none of them is called correct. All copies are level-matched. Sources are website or human-teacher clips only. Research use, tier=research.</p>"""]
for sid, lab, ex, coll, n, items in rows:
    H.append(f'<section aria-labelledby="h-{sid}"><h2 id="h-{sid}">{html.escape(lab)} <small>as in "{ex}" ({n} converted voices; real clip from {html.escape(coll)})</small></h2><div class="row">')
    for label, fn, kind in items:
        H.append(f'<button type="button" class="{"src" if kind=="src" else ""}" data-a="audio/{fn}" aria-pressed="false">{html.escape(label)}</button>')
    H.append("</div></section>")
H.append("""</main><script>
let cur=null,btn=null;
document.addEventListener('click',e=>{const b=e.target.closest('button[data-a]');if(!b)return;
 if(cur){cur.pause();btn.setAttribute('aria-pressed','false')}
 if(btn===b&&!cur.paused===false&&false){}
 cur=new Audio(b.dataset.a);btn=b;b.setAttribute('aria-pressed','true');cur.play();cur.onended=()=>b.setAttribute('aria-pressed','false')});
</script></body></html>""")
open(L + "/index.html", "w").write("\n".join(H)); print("rows", [(r[0], r[4]) for r in rows])

"""Private review page for bake4. usage (laptop): bake4_page.py WORKDIR OUTDIR
WORKDIR: live/<sid>.wav, bake3/<sid>.wav, bake4/<sid>.wav (only CHANGED sounds), judge.json ({sid: {verdict, reason}} from the blind sub-agent), bar_manifest.json, bar/ (human clips: rumi/, picked/).
Per CHANGED sound: human clip(s), current live take, bake3 take, bake4 take, the blind judge's verdict, a verdict field and a Download button. Small files only (22 kHz mono wav, a few hundred ms)."""
import sys, os, json, shutil, html
W, O = sys.argv[1:3]; m = json.load(open(f"{W}/bar_manifest.json")); jd = json.load(open(f"{W}/judge.json")) if os.path.exists(f"{W}/judge.json") else {}
for d in ("live", "bake3", "bake4", "bar"): os.makedirs(f"{O}/audio/{d}", exist_ok=True)
sec = []
for s in m["sounds"]:
    sid = s["sid"]
    if not os.path.exists(f"{W}/bake4/{sid}.wav"): continue
    for d in ("live", "bake3", "bake4"): shutil.copy(f"{W}/{d}/{sid}.wav", f"{O}/audio/{d}/{sid}.wav")
    bar = [("Human clip (Rumi library)", r["file"]) for r in s["rumi"] if not r["synthetic"]] + [("Human clip (VCTK, CC BY 4.0)", d["file"]) for d in s["dataset"] if d["kind"] == "vctk"]
    cells = []
    for i, (lab, f) in enumerate(bar[:2]):
        dst = f"audio/bar/{sid}_{i}.wav"; shutil.copy(f"{W}/bar/{f}", f"{O}/{dst}"); cells.append(f'<div class="c"><b>{lab}</b><audio controls preload="none" src="{dst}"></audio></div>')
    j = jd.get(sid, {}); jl = f'<small>blind machine judge: <b>{html.escape(j.get("verdict", "-"))}</b>. {html.escape(j.get("reason", ""))}</small>' if j else ""
    sec.append(f'<section data-sid="{sid}"><h3>{sid}</h3><div class="g">{"".join(cells)}<div class="c"><b>Live now (Yg9_250)</b><audio controls preload="none" src="audio/live/{sid}.wav"></audio></div>'
               f'<div class="c"><b>bake3</b><audio controls preload="none" src="audio/bake3/{sid}.wav"></audio></div><div class="c"><b>bake4 (new)</b><audio controls preload="none" src="audio/bake4/{sid}.wav"></audio></div></div>{jl}'
               f'<label>Your verdict <select><option value="">-</option><option>bake4 better</option><option>bake3 better</option><option>live better</option><option>same</option><option>all bad</option></select></label> <input placeholder="comment" size=30></section>')
page = ('<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Phonics bake4 (private)</title>'
 '<style>body{font:16px system-ui;margin:0 auto;max-width:1000px;padding:16px;color:#1c2330}section{border-top:1px solid #d5d9e0;padding:10px 0}.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}audio{width:100%;display:block}small{display:block;color:#566}select,input,button{min-height:44px;font:inherit}h3{margin:.2em 0}</style>'
 '<h1>Phonics bake4: weak sounds</h1><p>PRIVATE. Only sounds that changed are shown. Nothing is deployed: you decide by ear. Listen to the human clip first, then Live now, bake3, bake4. The machine line is a blind measure, not an ear. Pick a verdict, then Download.</p><button id=dl>Download verdicts</button>'
 + "".join(sec) +
 "<script>dl.onclick=()=>{const o={};document.querySelectorAll('section').forEach(s=>{const v=s.querySelector('select').value,c=s.querySelector('input').value;if(v||c)o[s.dataset.sid]={verdict:v,comment:c}});const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(o,null,1)],{type:'application/json'}));a.download='bake4_verdicts.json';a.click()}</script>")
open(f"{O}/index.html", "w").write(page); print("page", len(sec), "sounds", O)

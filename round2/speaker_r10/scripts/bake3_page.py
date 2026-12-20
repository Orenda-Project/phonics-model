"""Build the private review page. usage (laptop): bake3_page.py WORKDIR OUTDIR
WORKDIR holds: cur/<sid>.wav, new/<sid>.wav, selection.json (new takes' critic lines), judge.json (optional, per-sound verdict), bar_manifest.json (the compare manifest), bar/rumi, bar/picked.
Per sound: the human bar clips (non-synthetic Rumi library clips + dataset clips, up to 3), the current take, the new take, a verdict field and a Download button."""
import sys, os, json, shutil, html
W, O = sys.argv[1:3]; m = json.load(open(f"{W}/bar_manifest.json")); sel = json.load(open(f"{W}/selection.json"))
jd = json.load(open(f"{W}/judge.json")) if os.path.exists(f"{W}/judge.json") else {}
for d in ("cur", "new", "bar"): os.makedirs(f"{O}/audio/{d}", exist_ok=True)
sec = []
for s in m["sounds"]:
    sid = s["sid"]
    if not os.path.exists(f"{W}/new/{sid}.wav"): continue
    shutil.copy(f"{W}/cur/{sid}.wav", f"{O}/audio/cur/{sid}.wav"); shutil.copy(f"{W}/new/{sid}.wav", f"{O}/audio/new/{sid}.wav")
    bar = [("Rumi library", r["file"]) for r in s["rumi"] if not r["synthetic"]] + [("Human dataset clip", d["file"]) for d in s["dataset"]]
    cells = []
    for i, (lab, f) in enumerate(bar[:3]):
        dst = f"audio/bar/{sid}_{i}.wav"; shutil.copy(f"{W}/bar/{f}", f"{O}/{dst}"); cells.append(f'<div class="c"><b>Human: {lab}</b><audio controls preload="none" src="{dst}"></audio></div>')
    r = sel.get(sid, {}); j = jd.get(sid, {})
    crit = f'critic hears: {html.escape(r.get("phones","") or "-")} | {"vowel heard" if r.get("vowel") else "no vowel"}, {"target heard" if r.get("target") else "target NOT heard"} | teacher {r.get("t5","")}'
    jl = f'<small>machine judge (WavLM distance to human clips, tail-vowel): {html.escape(j.get("overall",""))}. {html.escape(j.get("note",""))}</small>' if j else ""
    sec.append(f'<section data-sid="{sid}"><h3>{sid}</h3><div class="g">{"".join(cells)}<div class="c"><b>Current (shipped)</b><audio controls preload="none" src="audio/cur/{sid}.wav"></audio></div>'
               f'<div class="c"><b>New</b><audio controls preload="none" src="audio/new/{sid}.wav"></audio><small>{crit}</small></div></div>{jl}'
               f'<label>Verdict <select><option value="">-</option><option>new better</option><option>current better</option><option>same</option><option>both bad</option></select></label> <input placeholder="comment" size=30></section>')
page = ('<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Phonics bake3: current vs new (private)</title>'
 '<style>body{font:16px system-ui;margin:0 auto;max-width:960px;padding:16px;color:#1c2330}section{border-top:1px solid #d5d9e0;padding:10px 0}.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:12px}audio{width:100%;display:block}small{display:block;color:#566}select,input,button{min-height:44px;font:inherit}h3{margin:.2em 0}</style>'
 '<h1>Phonics bake3: current vs new</h1><p>PRIVATE. For each sound, listen to the human clips first, then Current, then New. The machine lines are not ears. Pick a verdict, then Download.</p><button id=dl>Download verdicts</button>'
 + "".join(sec) +
 "<script>dl.onclick=()=>{const o={};document.querySelectorAll('section').forEach(s=>{const v=s.querySelector('select').value,c=s.querySelector('input').value;if(v||c)o[s.dataset.sid]={verdict:v,comment:c}});const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(o,null,1)],{type:'application/json'}));a.download='bake3_verdicts.json';a.click()}</script>")
open(f"{O}/index.html", "w").write(page); print("page", len(sec), "sounds", O)

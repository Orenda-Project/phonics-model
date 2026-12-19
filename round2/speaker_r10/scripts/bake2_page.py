"""Build the private listening page (not published, not sent). usage: bake2_page.py PAGE_DIR  (PAGE_DIR has audio/{cur,any,p228}/<sid>.wav and data/audit_*.json, sel_*.json)"""
import sys, json, html, os
D = sys.argv[1]; L = lambda n: json.load(open(f"{D}/data/{n}.json"))
cur, an, p2 = L("audit_cur"), L("audit_any"), L("audit_p228"); sel = L("sel_any")
def cell(label, sid, key, a, extra=""):
    st = ("vowel heard" if a["vowel"] else "no vowel") + (", target heard" if a["target"] else ", target NOT heard")
    return f'<div class="c"><b>{label}</b> <small>{extra}</small><audio controls preload="none" src="audio/{key}/{sid}.wav"></audio><small>critic hears: {html.escape(a["phones"]) or "-"} | {st} | teacher {a["v6"]:.2f}</small></div>'
rows = ""
for sid in cur:
    s = sel[sid]; ex = f'{s["model"]} {s["voice"].replace("vctk_","")}'
    rows += (f'<section data-sid="{sid}"><h3>{sid}</h3><div class="g">{cell("Current (Yg9_250, p228)", sid, "cur", cur[sid])}{cell("New, best of any voice", sid, "any", an[sid], ex)}{cell("New, p228 voice only", sid, "p228", p2[sid])}</div>'
             f'<label>Verdict <select><option value="">-</option><option>new better</option><option>current better</option><option>same</option><option>both bad</option></select></label> <input placeholder="comment"></section>\n')
open(f"{D}/index.html", "w").write(f"""<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Phonics takes: current vs wider search (private)</title>
<style>body{{font:16px system-ui;margin:0 auto;max-width:960px;padding:16px;color:#1c2330}}section{{border-top:1px solid #d5d9e0;padding:10px 0}}.g{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:12px}}audio{{width:100%;display:block}}small{{display:block;color:#566}}select,input,button{{min-height:44px;font:inherit}}h3{{margin:.2em 0}}</style>
<h1>Phonics takes: current vs wider search</h1><p>PRIVATE. Listen to the three takes for each sound; the critic lines are machine output, not ears. Pick a verdict, then Download.</p><button id=dl>Download verdicts</button>
{rows}<script>dl.onclick=()=>{{const o={{}};document.querySelectorAll('section').forEach(s=>{{const v=s.querySelector('select').value,c=s.querySelector('input').value;if(v||c)o[s.dataset.sid]={{verdict:v,comment:c}}}});const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(o,null,1)],{{type:'application/json'}}));a.download='bake2_verdicts.json';a.click()}}</script>""")
print("ok", len(cur))

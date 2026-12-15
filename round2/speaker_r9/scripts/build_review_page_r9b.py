"""r9b copy (2026-12-15): mp3 mono output, verdict Correct/Wrong only. Reusable review-page builder for the phonics speakers (round 4 and later). Round 5 copy: identical to round 4 plus one optional key, a sound entry may carry "section": "heading text" (and "section_note") which prints a heading before that card (used for the copy-synthesis section).

usage:  python build_review_page.py config.json OUT_DIR [--no-loudnorm]

config.json
{
  "round": "r4",                       # used in the file name speaker_<round>_review_<date>.json and the localStorage key
  "title": "Speaker round 4: listening and review",
  "intro": "plain text shown at the top (what is on the page, who has NOT listened, ...)",
  "faults": ["robotic", "background noise", ...],          # optional, default list below
  "sounds": [
    {"sid": "stop-p", "letters": "p", "example": "pig", "ipa": "p",
     "refs":   [{"key": "human",  "label": "Reference (correct): human teacher take", "src": "/abs/path.wav", "note": "noise floor -27 dB, naturalness 1.9"}],
     "models": [{"key": "old",    "label": "Old model: Piper r2b",  "src": "/abs/path.wav", "note": "..."},
                {"key": "new",    "label": "New model: tiny r4",    "src": "/abs/path.wav", "note": "..."}]}
  ]
}
A ref or model may omit "src" (shown as "no clip"). The page is ONE self-contained html file with relative audio paths (audio/ next to it), no server, no libraries, works from file://.
Audio is copied (and loudness-matched to -20 LUFS for playback only, same gain idea for every clip) with ffmpeg; use --no-loudnorm to copy as is.
Review data: autosaved in localStorage on every change; "Download my review" saves speaker_<round>_review_<date>.json:
  {"round","date","overall_comment","reviews":[{"sound","model","verdict","faults":[...],"comment"}]}
Put downloaded files in round2/reviews/ (the next round reads that folder).
Keys: space = play/stop the current clip, 1 = Correct, 2 = Wrong, n / p = next / previous clip.
"""
import os, sys, json, html, shutil, subprocess

DEFAULT_FAULTS = ["robotic", "background noise", "wrong sound", "letter name", "added vowel", "too long", "too short", "cut off"]


def prep_audio(src, dst, loud):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if loud:
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-af", "loudnorm=I=-20:TP=-2:LRA=7,apad=pad_dur=0.1", "-ar", "22050", "-ac", "1", "-c:a", "libmp3lame", "-b:a", "48k", dst], check=True)
    else:
        shutil.copyfile(src, dst)


def build(cfg, out, loud=True):
    os.makedirs(f"{out}/audio", exist_ok=True)
    faults = cfg.get("faults", DEFAULT_FAULTS)
    cards = []; model_keys = []
    for s in cfg["sounds"]:
        sid = s["sid"]; blocks = []
        for kind, items in (("ref", s.get("refs", [])), ("model", s.get("models", []))):
            for it in items:
                key = it["key"]
                if kind == "model" and key not in model_keys: model_keys.append(key)
                if it.get("src") and os.path.exists(it["src"]):
                    rel = f"audio/{sid}__{key}.mp3"; prep_audio(it["src"], f"{out}/{rel}", loud)
                else:
                    rel = ""
                note = f'<div class="note">{html.escape(it["note"])}</div>' if it.get("note") else ""
                play = (f'<button class="play" data-src="{rel}" type="button">&#9654; Play</button>' if rel else '<span class="none">no clip</span>')
                if kind == "ref":
                    blocks.append(f'<div class="clip ref" data-sid="{html.escape(sid)}" data-model="{html.escape(key)}" tabindex="0"><div class="lab">{html.escape(it["label"])}</div>{play}{note}</div>')
                else:
                    fl = "".join(f'<label class="f"><input type="checkbox" data-fault="{html.escape(f)}"> {html.escape(f)}</label>' for f in faults)
                    blocks.append(
                        f'<div class="clip model" data-sid="{html.escape(sid)}" data-model="{html.escape(key)}" tabindex="0"><div class="lab">{html.escape(it["label"])}</div>{play}{note}'
                        f'<div class="verdicts" role="group" aria-label="Verdict"><button type="button" class="v" data-v="correct">Correct</button><button type="button" class="v" data-v="wrong">Wrong</button></div>'
                        f'<div class="faults">{fl}</div><textarea class="cm" rows="2" placeholder="Comment (optional)"></textarea></div>')
        sec = (f'<h2 class="sec">{html.escape(s["section"])}</h2>' + (f'<p class="secnote">{html.escape(s["section_note"])}</p>' if s.get("section_note") else '')) if s.get("section") else ''
        ipa = f' <span class="ipa">/{html.escape(s["ipa"])}/</span>' if s.get("ipa") else ""
        cards.append(sec + f'<section class="card" id="s-{html.escape(sid)}" data-sid="{html.escape(sid)}"><div class="left"><div class="letters">{html.escape(s["letters"])}</div>'
                     f'<div class="ex">as in <b>{html.escape(s["example"])}</b>{ipa}</div><div class="sid">{html.escape(sid)}</div><div class="done" aria-live="polite"></div></div><div class="clips">{"".join(blocks)}</div></section>')
    n = len(cfg["sounds"])
    css = """
body{font:18px/1.45 system-ui,Segoe UI,Arial,sans-serif;margin:0;color:#14181d;background:#f5f6f8}
header{position:sticky;top:0;z-index:5;background:#fff;border-bottom:2px solid #c9ced6;padding:10px 16px}
h1{font-size:1.25rem;margin:0 0 4px}.intro{font-size:.95rem;max-width:70rem;margin:4px 0 8px}
.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.bar button,.bar label.btn{min-height:48px;padding:8px 16px;font:inherit;border:2px solid #1d3a5f;border-radius:10px;background:#e9f0fa;cursor:pointer}
#count{font-weight:700;margin-left:8px}
textarea{width:100%;box-sizing:border-box;font:inherit;border:2px solid #aab3c0;border-radius:8px;padding:6px}
#overall{margin-top:8px}
main{padding:12px 16px 80px;max-width:78rem;margin:auto}
h2.sec{font-size:1.3rem;margin:28px 0 4px;border-top:4px solid #1d3a5f;padding-top:10px}.secnote{margin:0 0 6px;font-size:.95rem;max-width:62rem}
.card{display:flex;gap:18px;background:#fff;border:2px solid #d5d9e0;border-radius:14px;margin:14px 0;padding:14px}
.card.complete{border-color:#2d7a3e}
.left{flex:0 0 9rem}.letters{font-size:3.2rem;font-weight:800;line-height:1}.ex{font-size:1.1rem;margin-top:6px}.ipa{color:#555}.sid{font-size:.8rem;color:#666;margin-top:4px}.done{font-size:.85rem;color:#2d7a3e;font-weight:700}
.clips{flex:1;display:grid;grid-template-columns:repeat(auto-fit,minmax(15rem,1fr));gap:12px}
.clip{border:2px solid #d5d9e0;border-radius:10px;padding:10px;background:#fafbfc}
.clip.ref{background:#eaf6ec;border-color:#69a977}
.clip.cur{outline:4px solid #1d6fd1}
.lab{font-weight:700;margin-bottom:6px}.note{font-size:.8rem;color:#444;margin-top:6px}.none{color:#777}
button.play{min-height:52px;min-width:120px;font:inherit;font-weight:700;border:2px solid #1d3a5f;border-radius:10px;background:#fff;cursor:pointer}
button.play.on{background:#1d3a5f;color:#fff}
.verdicts{display:flex;gap:6px;margin-top:10px}.verdicts .v{flex:1;min-height:52px;font:inherit;font-weight:700;border:2px solid #7a8494;border-radius:10px;background:#fff;cursor:pointer}
.verdicts .v[data-v=correct].sel{background:#2d7a3e;color:#fff;border-color:#2d7a3e}.verdicts .v[data-v=close].sel{background:#d9a21b;color:#000;border-color:#d9a21b}.verdicts .v[data-v=wrong].sel{background:#b3261e;color:#fff;border-color:#b3261e}
.faults{display:flex;flex-wrap:wrap;gap:4px 10px;margin:8px 0;font-size:.9rem}.f{display:inline-flex;align-items:center;min-height:32px;gap:4px}.f input{width:22px;height:22px}
button:focus-visible,textarea:focus-visible,input:focus-visible,.clip:focus-visible{outline:4px solid #1d6fd1;outline-offset:2px}
@media(max-width:700px){.card{flex-direction:column}.left{flex:none}}
"""
    js = """
const ROUND=%ROUND%, N=%N%, KEY='speaker_'+ROUND+'_review';
let S={overall:'',items:{}}; try{S=JSON.parse(localStorage.getItem(KEY))||S}catch(e){}
const audio=document.getElementById('a'); let cur=null, playing=null;
function k(c){return c.dataset.sid+'|'+c.dataset.model}
function get(c){return S.items[k(c)]||(S.items[k(c)]={verdict:'',faults:[],comment:''})}
function save(){try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){} count()}
function paint(){document.getElementById('overall').value=S.overall||'';
 document.querySelectorAll('.clip.model').forEach(c=>{const it=S.items[k(c)]||{verdict:'',faults:[],comment:''};
  c.querySelectorAll('.v').forEach(b=>b.classList.toggle('sel',b.dataset.v===it.verdict));
  c.querySelectorAll('input[data-fault]').forEach(i=>i.checked=it.faults.includes(i.dataset.fault));
  c.querySelector('.cm').value=it.comment||''});count()}
function count(){let n=0;document.querySelectorAll('.card').forEach(card=>{const ms=[...card.querySelectorAll('.clip.model')];
  const ok=ms.length>0&&ms.every(c=>(S.items[k(c)]||{}).verdict);card.classList.toggle('complete',ok);card.querySelector('.done').textContent=ok?'reviewed':'';if(ok)n++});
 document.getElementById('count').textContent='reviewed '+n+' of '+N}
function setCur(c){if(cur)cur.classList.remove('cur');cur=c;if(c){c.classList.add('cur')}}
function play(c){const b=c.querySelector('.play');if(!b||!b.dataset.src)return;
 if(playing===b){audio.pause();return}
 audio.src=b.dataset.src;audio.play();if(playing)playing.classList.remove('on');playing=b;b.classList.add('on')}
audio.addEventListener('ended',()=>{if(playing){playing.classList.remove('on');playing=null}});audio.addEventListener('pause',()=>{if(playing){playing.classList.remove('on');playing=null}});
document.querySelectorAll('.clip').forEach(c=>{c.addEventListener('focusin',()=>setCur(c));c.addEventListener('click',()=>setCur(c))});
document.querySelectorAll('button.play').forEach(b=>b.addEventListener('click',()=>{play(b.closest('.clip'))}));
document.querySelectorAll('.clip.model').forEach(c=>{
 c.querySelectorAll('.v').forEach(b=>b.addEventListener('click',()=>{const it=get(c);it.verdict=(it.verdict===b.dataset.v?'':b.dataset.v);save();paint()}));
 c.querySelectorAll('input[data-fault]').forEach(i=>i.addEventListener('change',()=>{const it=get(c);it.faults=[...c.querySelectorAll('input[data-fault]')].filter(x=>x.checked).map(x=>x.dataset.fault);save()}));
 c.querySelector('.cm').addEventListener('input',e=>{get(c).comment=e.target.value;save()})});
document.getElementById('overall').addEventListener('input',e=>{S.overall=e.target.value;save()});
document.addEventListener('keydown',e=>{const t=e.target.tagName;if(t==='TEXTAREA'||t==='INPUT'&&e.target.type==='text'||e.ctrlKey||e.metaKey||e.altKey)return;
 const all=[...document.querySelectorAll('.clip')];
 if(e.key===' '&&cur&&t!=='BUTTON'){e.preventDefault();play(cur)}
 else if(['1','2'].includes(e.key)&&cur&&cur.classList.contains('model')){const it=get(cur);it.verdict=['correct','wrong'][+e.key-1];save();paint()}
 else if(e.key==='n'||e.key==='p'){const i=all.indexOf(cur);const j=e.key==='n'?Math.min(all.length-1,i+1):Math.max(0,i-1);const c=all[j<0?0:j];c.focus();c.scrollIntoView({block:'center'})}});
function data(){const reviews=[];document.querySelectorAll('.clip.model').forEach(c=>{const it=S.items[k(c)];if(it&&(it.verdict||it.faults.length||it.comment))reviews.push({sound:c.dataset.sid,model:c.dataset.model,verdict:it.verdict,faults:it.faults,comment:it.comment})});
 return {round:ROUND,date:new Date().toISOString().slice(0,10),overall_comment:S.overall,reviews}}
function download(){const d=data();const b=new Blob([JSON.stringify(d,null,1)],{type:'application/json'});const a=document.createElement('a');a.href=URL.createObjectURL(b);a.download='speaker_'+ROUND+'_review_'+d.date+'.json';document.body.appendChild(a);a.click();a.remove()}
function asText(){const d=data();let t='Speaker '+ROUND+' review '+d.date+'\\nOverall: '+(d.overall_comment||'-')+'\\n\\n';d.reviews.forEach(r=>{t+=r.sound+' | '+r.model+' | '+(r.verdict||'-')+' | '+(r.faults.join(', ')||'-')+' | '+(r.comment||'')+'\\n'});return t}
document.getElementById('dl').onclick=download;
document.getElementById('cp').onclick=()=>{const t=asText();(navigator.clipboard?navigator.clipboard.writeText(t):Promise.reject()).then(()=>alert('Copied.'),()=>{const w=document.getElementById('fallback');w.style.display='block';w.value=t;w.select()})};
document.getElementById('imp').addEventListener('change',e=>{const f=e.target.files[0];if(!f)return;const r=new FileReader();r.onload=()=>{try{const d=JSON.parse(r.result);S={overall:d.overall_comment||'',items:{}};(d.reviews||[]).forEach(x=>{S.items[x.sound+'|'+x.model]={verdict:x.verdict||'',faults:x.faults||[],comment:x.comment||''}});save();paint();alert('Imported '+(d.reviews||[]).length+' reviews.')}catch(err){alert('Could not read that file.')}};r.readAsText(f)});
paint();
"""
    js = js.replace("%ROUND%", json.dumps(cfg.get("round", "r")).replace("</", "<\\/")).replace("%N%", str(n))
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{html.escape(cfg.get("title", "Speaker review"))}</title><style>{css}</style></head><body>
<header><h1>{html.escape(cfg.get("title", "Speaker review"))}</h1><p class="intro">{html.escape(cfg.get("intro", ""))}</p>
<div class="bar"><button id="dl" type="button">Download my review</button><button id="cp" type="button">Copy review as text</button><label class="btn">Import review<input id="imp" type="file" accept=".json,application/json" hidden></label><span id="count"></span></div>
<textarea id="overall" rows="2" placeholder="Overall comment (optional). Your answers are saved in this browser automatically; use Download to keep a file."></textarea><textarea id="fallback" rows="6" style="display:none"></textarea></header>
<main>{"".join(cards)}</main><audio id="a"></audio><script>{js}</script></body></html>"""
    open(f"{out}/index.html", "w").write(page)
    return n


if __name__ == "__main__":
    cfg = json.load(open(sys.argv[1])); out = sys.argv[2]
    print("sounds", build(cfg, out, "--no-loudnorm" not in sys.argv), "->", out + "/index.html")

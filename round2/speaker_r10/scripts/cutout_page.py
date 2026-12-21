"""Gauntlet S: private review page for the human cut-out set. Runs on the laptop.
usage: cutout_page.py SETNAME [JUDGE.json] [PREVSET]   (PREVSET = the first-pass set Kamal already heard; shown beside every sound that changed)   (SETNAME = dir under res/cutout on spark; JUDGE.json = {sid: {"verdict": better|same|worse, "reason": str}})
-> ~/Documents/free_work/phonics-review-pages/phonics_cutout/{index.html,audio/}. Copies small wavs only. Bar clips: Rumi library (BSD) and VCTK cut-outs; no harvest, no synthetic."""
import sys, os, json, subprocess, html, shutil
name = sys.argv[1]; judge = json.load(open(sys.argv[2])) if len(sys.argv) > 2 and sys.argv[2] != "-" else {}; prevset = sys.argv[3] if len(sys.argv) > 3 else None
P = os.path.expanduser("~/Documents/free_work/phonics-review-pages/phonics_cutout"); RS = "spark:kamal/phonics-model/round2/speaker_r10/res"
for d in ("bar", "live", "cut"): os.makedirs(f"{P}/audio/{d}", exist_ok=True)
T = P + "/.tmp"; shutil.rmtree(T, ignore_errors=True); os.makedirs(T)
subprocess.run(["rsync", "-a", "--delete", f"{RS}/cutout/{name}/best_clean/", f"{P}/audio/cut/"], check=True)
subprocess.run(["rsync", "-a", f"{RS}/bake/Yg9_250fix_p228/best_clean/", "--exclude=*__*", "--include=*.wav", "--exclude=*", f"{P}/audio/live/"], check=True)
subprocess.run(["rsync", "-a", f"{RS}/cutout/{name}/best_clean.json", f"{RS}/bake3/bar/manifest.json", T + "/"], check=True)
prev = {}
if prevset:
    os.makedirs(f"{P}/audio/first", exist_ok=True); subprocess.run(["rsync", "-a", f"{RS}/cutout/{prevset}/best_clean/", T + "/first/"], check=True); subprocess.run(["rsync", "-a", f"{RS}/cutout/{prevset}/best_clean.json", T + "/prev.json"], check=True); prev = json.load(open(T + "/prev.json"))
    for f in os.listdir(f"{P}/audio/first"): os.remove(f"{P}/audio/first/{f}")
best = json.load(open(T + "/best_clean.json")); man = json.load(open(T + "/manifest.json")); bar = {}
for s in man["sounds"]:
    L = [(r["file"], "Human (Rumi library, " + r["accent"] + ")") for r in s["rumi"] if not r["synthetic"]] + [(d["file"], "Human (VCTK cut-out, other speaker)") for d in s["dataset"] if d["kind"] == "vctk"]
    bar[s["sid"]] = L[:3]
need = [f for L in bar.values() for f, _ in L]; open(T + "/files.txt", "w").write("\n".join(need) + "\n")
subprocess.run(["rsync", "-a", "--files-from", T + "/files.txt", f"{RS}/bake3/bar/", T + "/bar/"], check=True)
h = ['<!doctype html><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1"><title>Phonics cut-outs (private)</title><style>body{font:16px system-ui;margin:0 auto;max-width:1000px;padding:16px;color:#1c2330;background:#fff}section{border-top:1px solid #d5d9e0;padding:12px 0}.g{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}audio{width:100%;display:block}small{display:block;color:#4a5566;margin:6px 0}select,input,button{min-height:44px;font:inherit}h3{margin:.2em 0}.new{background:#eef6ee;padding:6px;border-radius:6px}.v-better{color:#17662a}.v-worse{color:#a12020}.v-same{color:#4a5566}</style>',
     '<h1>Phonics sounds cut from real speech</h1><p>PRIVATE. Nothing is deployed: you decide by ear. Each CUT-OUT is the real voice of VCTK speaker p228 (CC BY 4.0), the same person our model copies, cut out of a word she said. Held sounds are made longer by at most 3 times (the number is under each sound); nothing is re-made by a model. Where a sound changed since the first pass, the first-pass clip is shown too: if it sounds more human, say so and it goes back in. Listen to the human clip first, then LIVE, then CUT-OUT. The judge line is a machine, not an ear. Pick a verdict, then Download.</p><button id=dl>Download verdicts</button> <span id=cnt></span>']
cnt = {"better": 0, "same": 0, "worse": 0}
for sid, b in best.items():
    j = judge.get(sid, {}); v = j.get("verdict", ""); cnt[v] = cnt.get(v, 0) + 1 if v else 0
    h.append(f'<section data-sid="{sid}"><h3>{sid}</h3><div class="g">')
    for i, (f, lab) in enumerate(bar.get(sid, [])):
        dst = f"{sid}_{i}.wav"; shutil.copy(f"{T}/bar/{f}", f"{P}/audio/bar/{dst}"); h.append(f'<div><b>{lab}</b><audio controls preload="none" src="audio/bar/{dst}"></audio></div>')
    if not bar.get(sid): h.append("<div><b>No human clip for this sound</b></div>")
    h.append(f'<div><b>LIVE now (model)</b><audio controls preload="none" src="audio/live/{sid}.wav"></audio></div><div class="new"><b>CUT-OUT (real voice)</b><audio controls preload="none" src="audio/cut/{sid}.wav"></audio></div>')
    if prev.get(sid) and prev[sid].get("cand") != b.get("cand"):
        shutil.copy(f"{T}/first/{sid}.wav", f"{P}/audio/first/{sid}.wav"); h.append(f'<div><b>First pass (the one you heard before)</b><audio controls preload="none" src="audio/first/{sid}.wav"></audio></div>')
    h.append("</div>")
    w = b["word"]; src = ("joined from the words " + " + ".join(w)) if isinstance(w, list) else f'from the word "{w}" ({b["utt"]})'
    st = b.get("stretch"); note = f'{b.get("speaker", "p228")}, {src}, {b["target_dur"]} s' + (f', made longer {st} times' if st and st > 1.05 else (", natural length, not processed" if st else "")) + (". " + b["note"] if b.get("note") else "") + (". OTHER VOICE: p228 has no good recording of this sound, so this is VCTK speaker " + b["speaker"] + " (English woman, CC BY 4.0)" if b.get("speaker", "p228") != "p228" else "")
    h.append(f'<small>Source: {html.escape(note)}</small>')
    if v: h.append(f'<small>Blind judge: <b class="v-{v}">cut-out {v}</b>. {html.escape(j.get("reason", ""))}</small>')
    else: h.append("<small>Blind judge: not judged yet</small>")
    h.append('<label>Your verdict <select><option value="">-</option><option>cut-out better</option><option>first pass better</option><option>live better</option><option>same</option><option>both bad</option></select></label> <input placeholder="comment" size=30></section>')
h.append("<script>dl.onclick=()=>{const o={};document.querySelectorAll('section').forEach(s=>{const v=s.querySelector('select').value,c=s.querySelector('input').value;if(v||c)o[s.dataset.sid]={verdict:v,comment:c}});const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([JSON.stringify(o,null,1)],{type:'application/json'}));a.download='cutout_verdicts.json';a.click()}</script>")
if judge: h[1] += f'<p>Blind judge so far: cut-out better {cnt.get("better", 0)}, same {cnt.get("same", 0)}, worse {cnt.get("worse", 0)}.</p>'
open(P + "/index.html", "w").write("".join(h)); shutil.rmtree(T); print("page", P + "/index.html", len(best), "sounds")

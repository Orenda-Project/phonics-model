"""Build round1/listen/index.html. usage: python3 build_listen.py BEST_STEP
Needs (copied from spark into round1/listen_src/): real/<sid>.wav (website or teacher training clip, NOT reference-course),
r1/<sid>.wav (best checkpoint, per-class length), plus ../experiments/probe-piper-untuned/listen/ for the untuned voice.
All wavs are loudness-normalised (ffmpeg loudnorm, -20 LUFS) into listen/."""
import csv, json, os, subprocess, sys, html
H = os.path.dirname(os.path.abspath(__file__)); R1 = os.path.join(H, ".."); L = os.path.join(R1, "listen"); S = os.path.join(R1, "listen_src")
PROBE = os.path.join(R1, "..", "experiments", "probe-piper-untuned", "listen")
os.makedirs(L, exist_ok=True)
inv = list(csv.DictReader(open(os.path.join(R1, "..", "inventory", "en.tsv"), encoding="utf-8"), delimiter="\t"))
def norm(src, dst):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src, "-af", "loudnorm=I=-20:TP=-2:LRA=7", "-ar", "22050", "-ac", "1", dst], check=True)
def dur(p):
    import soundfile as sf; i = sf.info(p); return i.frames / i.samplerate
rows = []
for r in inv:
    sid = r["sid"]; a, b = [int(x) for x in r["target_ms"].split("-")]; mid = (a + b) / 2000
    items = []
    real = os.path.join(S, "real", sid + ".wav")
    if os.path.exists(real): norm(real, f"{L}/{sid}_real.wav"); items.append(("Real clip (training source)", f"{sid}_real.wav"))
    cand = [(abs(dur(os.path.join(PROBE, f"{sid}_ls{s}.wav")) - mid), s) for s in ("1.0", "1.5", "2.5")]
    s = min(cand)[1]; norm(os.path.join(PROBE, f"{sid}_ls{s}.wav"), f"{L}/{sid}_untuned.wav"); items.append((f"Untuned model (length {s})", f"{sid}_untuned.wav"))
    r1 = os.path.join(S, "r1", sid + ".wav")
    if os.path.exists(r1): norm(r1, f"{L}/{sid}_r1.wav"); items.append((f"Round 1 model (step {sys.argv[1]})", f"{sid}_r1.wav"))
    rows.append((sid, r["ipa_uk"], r["example"], items))
def li(sid, ipa, ex, items):
    btn = "".join(f'<button type="button" data-src="{f}" aria-label="Play {html.escape(l)} for {html.escape(ipa)}">&#9654; {html.escape(l)}</button>' for l, f in items)
    return f'<li><div class="say">{html.escape(ipa)}: should say /{html.escape(ipa)}/ as in {html.escape(ex)} <span class="id">({sid})</span></div><div class="row">{btn}</div></li>'
page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Round 1: listen</title><style>
body{{font:17px/1.5 system-ui,sans-serif;margin:0;padding:16px;max-width:900px;color:#1b1f23;background:#fafafa}}
h1{{font-size:1.4rem;margin:0 0 8px}} p.note{{margin:0 0 16px;max-width:60ch}}
ul{{list-style:none;padding:0;margin:0}} li{{padding:12px 0;border-top:1px solid #d5d9de}}
.say{{font-weight:600;margin-bottom:8px}} .id{{font-weight:400;color:#5a636d}}
.row{{display:flex;flex-wrap:wrap;gap:8px}}
button{{min-height:44px;min-width:44px;padding:8px 14px;font:inherit;border:1px solid #3a4756;border-radius:8px;background:#fff;color:#1b1f23;cursor:pointer}}
button:hover{{background:#eef1f5}} button:focus-visible{{outline:3px solid #1a5fd0;outline-offset:2px}} button.on{{background:#dfe9fb}}
</style></head><body><h1>Round 1: does the tuned model say the sound?</h1>
<p class="note">Internal, research only. Nobody has listened to the round 1 model yet, so no sound here is known to be right. Each row has the real clip, the untuned voice, and the round 1 model. All three are made equally loud. Please tell us what each one really says.</p>
<ul>{''.join(li(*x) for x in rows)}</ul>
<script>let a=null,b=null;document.querySelectorAll('button').forEach(x=>x.addEventListener('click',()=>{{if(a){{a.pause();b&&b.classList.remove('on')}}a=new Audio(x.dataset.src);b=x;x.classList.add('on');a.onended=()=>x.classList.remove('on');a.play()}}))</script>
</body></html>"""
open(os.path.join(L, "index.html"), "w", encoding="utf-8").write(page); print("rows", len(rows))

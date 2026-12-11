"""Build vcreview/sample/index.html (gitignored): 12 sounds, Play buttons for source, Alice (Seed-VC, owner's run), and 3 trial voices.
Copies audio from spark first:  python3 scripts/build_sample.py   (uses ssh/scp to spark; local only; contains reference-course-derived audio: INTERNAL, never publish)"""
import os, json, subprocess, shutil, html
import numpy as np
V = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
H = os.path.abspath(os.path.join(V, ".."))
S = os.path.join(V, "sample"); A = os.path.join(S, "audio"); os.makedirs(A, exist_ok=True)
R = "spark:kamal/phonics-model/"
SOUNDS = [("cons-s", "s"), ("cons-f", "f"), ("cons-v", "v"), ("cons-z", "z"), ("cons-h", "h"), ("cons-l", "l"), ("cons-r", "r"), ("cons-n", "n"), ("stop-j", "j"), ("digraph-ch", "ch"), ("digraph-th-quiet", "th (as in thin)"), ("short-a", "short a")]
VOICES = [("p225", "UK woman (VCTK p225)"), ("p299", "US woman (VCTK p299)"), ("p232", "UK man (VCTK p232)")]
rows = [json.loads(l) for l in open(os.path.join(H, "refdata", "manifest.jsonl"))]
rc2name = {r["sid"] + "|" + r["path"]: r["src_file"].replace(".mp3", "") for r in rows if r["source"] == "readingcraft"}
meas = {r["id"]: r for r in json.load(open(os.path.join(V, "results", "part1_all.json")))}
items = []
for sid, label in SOUNDS:
    cand = [r for r in rows if r["sid"] == sid and r["source"] == "human_ak2"] or [r for r in rows if r["sid"] == sid and r["source"] == "readingcraft"]
    r = cand[0]
    origin = "human" if r["source"] == "human_ak2" else "rc"
    name = os.path.splitext(r["path"].replace("clips/", "").replace("/", "_"))[0]
    owner_stem = f"human-{sid}" if origin == "human" else f"rc-{rc2name[sid + '|' + r['path']]}"
    items.append((sid, label, r, origin, name, owner_stem))
import soundfile as sf, librosa
def trim_save(src, dst):
    y, sr = sf.read(src); y = y.mean(1) if y.ndim > 1 else y
    e = librosa.feature.rms(y=y, frame_length=int(sr * .02), hop_length=int(sr * .005))[0]; db = 20 * np.log10(e + 1e-9)
    act = np.where(db > db.max() - 40)[0]; m = int(.03 * sr)
    a, b = max(0, act[0] * int(sr * .005) - m), min(len(y), act[-1] * int(sr * .005) + int(sr * .02) + m)
    y = y[a:b]; y = y / (np.abs(y).max() + 1e-9) * 0.7
    sf.write(dst, y, sr, subtype="PCM_16")
tmp = os.path.join(V, "work", "sample_raw"); os.makedirs(tmp, exist_ok=True)
out = []
for sid, label, r, origin, name, owner_stem in items:
    cells = []
    # source (refdata clip)
    rawsrc = os.path.join(tmp, f"{name}__srcraw.wav")
    if not os.path.exists(rawsrc):
        subprocess.run(["scp", "-q", f"spark:kamal/phonics-model/refdata/{r['path']}", rawsrc], check=True)  # audio is not kept in the local repo
    trim_save(rawsrc, os.path.join(A, f"{name}__src.wav"))
    cells.append(("Source", f"audio/{name}__src.wav", ""))
    # Alice (owner's Seed-VC take; spark ~/kamal/vc-phon/out)
    raw = os.path.join(tmp, f"{owner_stem}__seed.wav")
    if not os.path.exists(raw):
        subprocess.run(["scp", "-q", f"spark:kamal/vc-phon/out/{owner_stem}__seed.wav", raw], check=True)
    trim_save(raw, os.path.join(A, f"{owner_stem}__alice.wav"))
    m = meas.get(f"{owner_stem}__seed")
    note = ""
    if m:
        S_, C_ = m["S"], m["C"]
        note = f"voiced {S_['voiced']:.2f} to {C_['voiced']:.2f}; HF share {S_['hf3']:.2f} to {C_['hf3']:.2f}; loud part {S_['dur20']:.2f} to {C_['dur20']:.2f} s"
    cells.append(("Alice (Seed-VC)", f"audio/{owner_stem}__alice.wav", note))
    for v, vl in VOICES:
        raw = os.path.join(tmp, f"{v}_{name}.wav")
        if not os.path.exists(raw):
            subprocess.run(["scp", "-q", f"spark:kamal/phonics-model/vcreview/trial/f0/{v}/{name}.wav", raw], check=True)
        shutil.copy(raw, os.path.join(A, f"{v}_{name}.wav"))
        cells.append((vl, f"audio/{v}_{name}.wav", ""))
    out.append((sid, label, origin, cells))
h = ["<!doctype html><meta charset=utf-8><title>VC listening page (internal)</title><style>body{font:15px system-ui;margin:24px;max-width:1100px}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:6px 8px;vertical-align:top}button{padding:8px 14px;min-height:44px;min-width:44px;cursor:pointer}small{color:#555;display:block;max-width:190px}.warn{background:#fff3cd;padding:8px 12px;border:1px solid #e0c46c}</style>",
     "<h1>Voice conversion: listen and compare (internal research only)</h1>",
     "<p class=warn>Internal. Some rows are derived from the reference course (copyrighted): never publish or commit this folder. Measurements are not a verdict; so far only the owner has listened. The 'Alice' column is the owner's own Seed-VC run (his cut of the same recording), played as he heard it: it starts with a short click and about 0.15 s of near silence before the sound (the trial clips have that removed); the three voices are the trial (Seed-VC f0 44k, VCTK reference voices, CC BY 4.0) made from the source shown.</p>",
     "<table><tr><th>Sound</th><th>Source</th><th>Alice (Seed-VC)</th><th>Trial voice 1</th><th>Trial voice 2</th><th>Trial voice 3</th></tr>"]
for sid, label, origin, cells in out:
    h.append(f"<tr><td><b>{html.escape(label)}</b><small>{sid}; source: {'teacher take' if origin == 'human' else 'reference course'}</small></td>")
    for lab, path, note in cells:
        h.append(f"<td><button onclick=\"new Audio('{path}').play()\" aria-label=\"play {html.escape(lab)}\">&#9654; {html.escape(lab)}</button><small>{html.escape(note)}</small></td>")
    h.append("</tr>")
h.append("</table>")
open(os.path.join(S, "index.html"), "w").write("\n".join(h))
print("wrote", os.path.join(S, "index.html"), len(out), "rows")

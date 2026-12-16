"""Held-sound set from approved VCTK cut-outs: trim the edges (where the next vowel leaks in), stretch the steady middle to 0.40-0.60 s, fade out.
Only sounds a teacher holds (fricatives, nasals, l, r). Goal: teach the 'alone' voice to hold m/n/sh and stop with no added vowel.
usage (.venv-a, spark): hold10.py OUTDIR   -> OUTDIR/wavs/hold_*.wav, OUTDIR/clips.jsonl (for score6), OUTDIR/rows_all.csv (flag 250 alone)"""
import sys, os, json, random, numpy as np, soundfile as sf, librosa
R = os.path.expanduser("~/kamal/phonics-model/round2/vctk_cuts"); OUT = sys.argv[1]; METHOD = sys.argv[2] if len(sys.argv) > 2 else "pv512"; os.makedirs(f"{OUT}/wavs", exist_ok=True)
HOLD = set("cons-f cons-s digraph-sh digraph-th-quiet digraph-th-voiced cons-v cons-z digraph-zh cons-m cons-n digraph-ng cons-l cons-r".split())
VOICED = set("digraph-th-voiced cons-v cons-z digraph-zh cons-m cons-n digraph-ng cons-l cons-r".split())
if METHOD != "pv512": HOLD = VOICED
def tile(core, sr, tgt):  # repeat whole pitch periods from the middle, short crossfades: keeps harmonics intact (phase vocoder smears them)
    f0, v, _ = librosa.pyin(core, fmin=70, fmax=400, sr=sr, frame_length=512, hop_length=64)
    f = np.nanmedian(f0) if np.any(v) else np.nan
    if not np.isfinite(f): return None
    P = int(sr / f); k = max(2, int(0.03 * sr / P)); mid = len(core) // 2; a = max(0, mid - k * P // 2); seg = core[a:a + k * P]
    if len(seg) < k * P: return None
    x = core[:mid].copy(); xf = min(P // 2, 64); w = np.linspace(0, 1, xf)
    while len(x) < tgt * sr - (len(core) - mid):
        x[-xf:] = x[-xf:] * (1 - w) + seg[:xf] * w; x = np.concatenate([x, seg[xf:]])
    return np.concatenate([x, core[mid:]])
rows = {l.split("|")[0]: l.strip().split("|") for l in open(f"{R}/metadata_cuts_approved.csv") if l.strip()}
random.seed(1216); clips, out = [], []
for l in open(f"{R}/manifest_approved.jsonl"):
    m = json.loads(l); f = m["file"]
    if m["sound"] not in HOLD or f not in rows: continue
    y, sr = sf.read(f"{R}/wavs_approved/{f}", dtype="float32")
    n = len(y); a, b = int(n * .15), int(n * .85); core = y[a:b]
    if len(core) < int(.05 * sr): continue  # too little steady part to stretch
    tgt = random.uniform(.40, .60)
    if METHOD == "tile": z = tile(core, sr, tgt)
    else: nf = 2048 if METHOD == "pv2048" else 512; z = librosa.effects.time_stretch(core, rate=len(core) / (tgt * sr), n_fft=nf, hop_length=nf // 4)
    if z is None: continue
    fi, fo = int(.015 * sr), int(.030 * sr); z[:fi] *= np.linspace(0, 1, fi); z[-fo:] *= np.linspace(1, 0, fo)
    z = z / (np.abs(z).max() + 1e-9) * 0.7
    o = f"hold_{f}"; sf.write(f"{OUT}/wavs/{o}", z, sr)
    _, spk, ids = rows[f]; ids = ids.replace(" 249 ", " 250 ")
    clips.append({"row": o, "sid": m["sound"], "path": os.path.abspath(f"{OUT}/wavs/{o}"), "ls": 1.0, "dur": round(len(z) / sr, 3)})
    out.append(f"{o}|{spk}|{ids}")
open(f"{OUT}/clips.jsonl", "w").write("\n".join(json.dumps(c) for c in clips) + "\n")
open(f"{OUT}/rows_all.csv", "w").write("\n".join(out) + "\n")
print("held clips", len(clips))

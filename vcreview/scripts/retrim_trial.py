"""Fix the Seed-VC start artifact in the trial clips, then re-trim.
Seed-VC output starts with a short click ("blip", -6 to -30 dB re the sound) at t=0, then ~0.1-0.15 s of near silence, then the sound
(the input has a 0.15 s silence pad, so the real sound never starts before 0.15 s). conv_trial.py saved the clips with that blip still in.
Rule: if the file starts loud (above -40 dB re peak within the first 20 ms) the first 0.13 s is zeroed (the real sound starts at 0.15 s or later), then re-trim (40 dB below the peak, 30 ms margin) and rewrite the file and the manifest duration.
  python scripts/retrim_trial.py MODE"""
import sys, os, json
import numpy as np, soundfile as sf
V = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
mode = sys.argv[1]
mp = os.path.join(V, "trial", f"manifest_{mode}.jsonl")
rows = [json.loads(l) for l in open(mp)]
H, W = 110, 441  # 5 ms hop, 20 ms window at 22.05 kHz
fixed = 0
for r in rows:
    p = os.path.join(V, r["path"])
    y, sr = sf.read(p, dtype="float32")
    n = max(1, 1 + (len(y) - W) // H)
    idx = np.arange(W)[None, :] + H * np.arange(n)[:, None]
    e = 20 * np.log10(np.sqrt((np.pad(y, (0, max(0, idx.max() + 1 - len(y))))[idx] ** 2).mean(1)) + 1e-9)
    pk = e.max()
    on = e > pk - 40
    if on[:4].any():  # the file starts loud within 20 ms: the real sound cannot (input pad 0.15 s), so this is the blip; conv_trial.py kept the file start at raw t=0 in that case
        y[: int(0.13 * sr)] = 0
        fixed += 1
        r["blip_removed"] = True
    # re-trim
    e2 = 20 * np.log10(np.sqrt((np.pad(y, (0, max(0, idx.max() + 1 - len(y))))[idx] ** 2).mean(1)) + 1e-9)
    act = np.where(e2 > e2.max() - 40)[0]
    a, b = max(0, act[0] * H - 660), min(len(y), act[-1] * H + W + 660)
    y = y[a:b]
    sf.write(p, y, sr, subtype="PCM_16")
    r["duration"] = round(len(y) / sr, 3)
with open(mp, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print(mode, len(rows), "clips,", fixed, "blips removed")

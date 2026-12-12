"""Micro-variation measures that might explain 'robotic': F0 std (cents), jitter, shimmer, spectral-peak regularity. usage: prosody_feats.py clips.jsonl out.jsonl"""
import sys, json, numpy as np, soundfile as sf, parselmouth
from parselmouth.praat import call
out = open(sys.argv[2], "w")
for l in open(sys.argv[1]):
    r = json.loads(l); y, sr = sf.read(r["path"], dtype="float64"); y = y.mean(1) if y.ndim > 1 else y; m = dict(r)
    try:
        s = parselmouth.Sound(y, sr); p = s.to_pitch_ac(time_step=0.005, pitch_floor=70, pitch_ceiling=500); f = p.selected_array["frequency"]; f = f[f > 0]
        m["voiced_n"] = int(len(f)); m["f0_std_c"] = float(np.std(1200 * np.log2(f / np.median(f)))) if len(f) > 8 else float("nan")
        pp = call(s, "To PointProcess (periodic, cc)", 70, 500)
        m["jitter"] = float(call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)) if call(pp, "Get number of points") > 6 else float("nan")
        m["shimmer"] = float(call([s, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6)) if call(pp, "Get number of points") > 6 else float("nan")
    except Exception as e: m["err"] = str(e)[:60]
    out.write(json.dumps(m) + "\n")

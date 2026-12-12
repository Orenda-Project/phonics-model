"""Hard output gate: exact digital silence before the onset and after the release (a noise bed is never played). Plain numpy. Same rule as prep7.py's training gate."""
import numpy as np


def gate(y, sr=22050, thr_db=-45.0, lead_ms=15, tail_ms=40):
    y = np.asarray(y, np.float32); pk = float(np.abs(y).max()) + 1e-9
    n = int(sr * 0.010); hop = int(sr * 0.005)
    if len(y) < n: return y
    k = (len(y) - n) // hop + 1; fr = y[np.arange(n)[None] + hop * np.arange(k)[:, None]]
    env = 20 * np.log10(np.sqrt((fr ** 2).mean(1) + 1e-12) / pk + 1e-9); act = np.where(env > thr_db)[0]
    if len(act) == 0: return y
    s = max(0, int((act[0] * 5 - lead_ms) * sr / 1000)); e = min(len(y), int(((act[-1] + 1) * 5 + 10 + tail_ms) * sr / 1000))
    z = np.zeros_like(y); z[s:e] = y[s:e]; r = int(0.01 * sr)
    m = min(r, e - s)
    z[s:s + m] *= np.linspace(0, 1, m); z[e - m:e] *= np.linspace(1, 0, m)
    return z

import numpy as np
import scipy.signal as _ss
from lib6 import rms, pink, SR
def phonise(x, rng, fixed=False, pad_to=None):
    """phone channel: level, 300-3400 Hz band-limit, optional room reverb, codec (8 kHz mu-law), long leading/trailing silence (total <= ~2.5 s so prepare()'s 2 s cut keeps the sound), noise floor that also fills the silence.
    fixed=True = the deterministic evaluation chain (300-3400, mu-law, white noise 15 dB SNR, level 0.5, padded to pad_to s with a random lead); eval clips are NEVER training clips."""
    x = np.asarray(x, np.float32); x = x / (np.abs(x).max() + 1e-9)
    lo, hi = (300., 3400.) if fixed else (rng.uniform(250, 400), rng.uniform(3000, 3800)); sos = _ss.butter(4, [lo, hi], "bandpass", fs=SR, output="sos"); x = _ss.sosfilt(sos, x).astype(np.float32)
    if not fixed and rng.random() < 0.35:
        L = int(rng.uniform(.1, .5) * SR); ir = rng.standard_normal(L) * np.exp(-np.arange(L) / SR * 6.9 / rng.uniform(.1, .5)); ir[0] = 1; w = rng.uniform(.2, .6)
        x = (x * (1 - w) + _ss.fftconvolve(x, ir * 0.4)[:len(x)] * w).astype(np.float32)
    if fixed or rng.random() < 0.6:   # codec: 8 kHz resample + mu-law 8 bit
        y = _ss.resample_poly(x, 1, 2); y = y / (np.abs(y).max() + 1e-9); mu = 255.; q = np.round(np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu) * 127) / 127; y = np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu
        x = _ss.resample_poly(y, 2, 1).astype(np.float32)[:len(x)] if len(x) >= 2 else x
    x = x / (np.abs(x).max() + 1e-9) * (0.5 if fixed else rng.uniform(.08, .9))
    if pad_to is not None: tot = int(pad_to * SR); lead = int(rng.uniform(0, max(1, tot - len(x)))) if tot > len(x) else 0; trail = max(0, tot - len(x) - lead)
    else: lead = int(rng.uniform(0, 1.0) * SR); trail = int(rng.uniform(0, max(0.01, min(1.5, 2.5 - lead / SR - len(x) / SR))) * SR)
    n = lead + len(x) + trail; act = rms(x); snr = 15.0 if fixed else rng.uniform(5, 32)
    nz = (rng.standard_normal(n).astype(np.float32) if (fixed or rng.random() < 0.5) else pink(n, rng)) * act * 10 ** (-snr / 20) / 1.0
    out = nz.copy(); out[lead:lead + len(x)] += x; return out.astype(np.float32)

"""Simple signal checks for stop consonants (and ch/j). Used for the diagnosis and for judging every candidate.
All times in ms, levels in dB relative to the clip's own peak. Plain numpy/scipy/soundfile.

features(path_or_array) -> dict
  dur        : active length (frames above -40 dB of peak)
  burst_t    : time of the burst from the start of the active part (largest rise of 2-10 kHz energy)
  burst_rise : 2-10 kHz level at the burst minus the mean level in the 30 ms before it (dB)  (a sharp burst is large)
  burst_lvl  : 2-10 kHz level at the burst relative to the clip's overall peak (dB)
  rel_ms     : release noise: time after the burst while the 2-10 kHz level stays within 25 dB of its peak
  lead_ms    : voiced time before the burst (voicing lead, expected for b d g j; none for p t k ch)
  tail_ms    : voiced time more than 40 ms after the burst whose level is above -30 dB (a trailing vowel / "uh")
  after_ms   : active time after the burst
  voiced_frac: share of active frames that look periodic
"""
import numpy as np, soundfile as sf
from scipy.signal import butter, sosfilt, resample_poly

HOPMS = 5.0


def load(p, sr_out=22050):
    y, sr = sf.read(p, dtype="float32")
    if y.ndim > 1: y = y.mean(1)
    if sr != sr_out:
        from math import gcd
        g = gcd(sr, sr_out); y = resample_poly(y, sr_out // g, sr // g).astype(np.float32)
    return y, sr_out


def _frames(y, sr, win_ms=10.0):
    hop = int(sr * HOPMS / 1000); w = int(sr * win_ms / 1000)
    n = max(1, (len(y) - w) // hop + 1)
    idx = np.arange(w)[None, :] + hop * np.arange(n)[:, None]
    return y[idx], hop


def features(y, sr=22050):
    y = np.asarray(y, np.float32)
    pk = float(np.abs(y).max()) + 1e-9
    fr, hop = _frames(y, sr)
    rms = np.sqrt((fr ** 2).mean(1) + 1e-12)
    env = 20 * np.log10(rms / pk + 1e-9)
    act = env > -40
    if not act.any(): return None
    s = int(np.argmax(act)); e = len(act) - int(np.argmax(act[::-1]))
    hb = sosfilt(butter(4, [2000, 10000], "bandpass", fs=sr, output="sos"), y)
    fh, _ = _frames(hb, sr); hrms = np.sqrt((fh ** 2).mean(1) + 1e-12); henv = 20 * np.log10(hrms / pk + 1e-9)
    # burst: largest rise of henv over 10 ms inside the active part
    k = 2
    rise = np.full(len(henv), -99.0)
    for i in range(s + k, e):
        rise[i] = henv[i] - henv[max(s, i - 6):i - 1].mean() if i - 1 > max(s, i - 6) else henv[i] - henv[i - k]
    bi = int(np.argmax(rise[s:e])) + s if e > s + k else s
    # voicing by normalised autocorrelation on 30 ms windows
    w = int(0.03 * sr); lo, hi = int(sr / 400), int(sr / 70)
    voiced = np.zeros(len(env), bool)
    for i in range(len(env)):
        a = i * hop; seg = y[a:a + w]
        if len(seg) < w or env[i] < -35: continue
        seg = seg - seg.mean(); ac = np.correlate(seg, seg, "full")[len(seg) - 1:]
        if ac[0] <= 0: continue
        ac = ac / ac[0]; voiced[i] = ac[lo:hi].max() > 0.5
    pre = voiced[s:bi]; lead = float(pre.sum() * HOPMS)
    post = np.arange(bi + int(40 / HOPMS), e)
    tail = float(sum(1 for i in post if i < len(voiced) and voiced[i] and env[i] > -30) * HOPMS)
    hp = henv[bi:min(len(henv), bi + 40)].max()
    rel = 0.0
    for i in range(bi, e):
        if henv[i] > hp - 25: rel = (i - bi + 1) * HOPMS
        elif i - bi > 4 and rel > 0 and henv[i] < hp - 25: break
    return {"dur": (e - s) * HOPMS, "burst_t": (bi - s) * HOPMS, "burst_rise": float(rise[bi]), "burst_lvl": float(henv[bi]),
            "rel_ms": rel, "lead_ms": lead, "tail_ms": tail, "after_ms": (e - bi) * HOPMS, "voiced_frac": float(voiced[s:e].mean())}

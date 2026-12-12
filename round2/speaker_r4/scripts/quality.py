"""Sound-quality numbers per clip (run on spark, .venv-a, TORCH_HOME=round2/speaker_r4/torchhub). usage: quality.py clips.jsonl out.jsonl
 utmos     : UTMOS22 strong (SpeechMOS, tarepan) on 16 kHz audio, 1-5. Trained on read sentences: isolated sounds are out of domain, so use it only as a relative number (real clips are the reference).
 floor_db  : 10th-percentile 5 ms frame level minus the RMS of the active part (dB; more negative = cleaner silence). Clips cut tight have no silence, so also:
 edge_db   : mean level of the first and last 30 ms minus active RMS (dB)
 hiss_db   : level of the 6-11 kHz band in the quietest 30% of frames, minus active RMS (dB): the noise bed / int8 hiss
 hnr       : mean harmonics-to-noise of voiced frames (Praat via parselmouth; nan for unvoiced sounds): low = rough or noisy voicing
 buzz      : share of voiced-frame energy above 4 kHz that sits on exact multiples of f0 minus the share between them is not measured; instead 'h4' = 4-8 kHz level relative to 0-4 kHz in voiced frames (dB). Metallic / robotic harmonics show as a high h4.
"""
import os, sys, json, numpy as np, soundfile as sf, torch, parselmouth
from scipy.signal import butter, sosfilt, resample_poly
dev = "cuda"
_U = None
def get_utmos():
    global _U
    if _U is None: _U = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).to(dev).eval()
    return _U
def utmos_of(y, sr=22050):
    y16 = resample_poly(y, 16000, sr).astype(np.float32) if sr != 16000 else y.astype(np.float32)
    if len(y16) < 8000: y16 = np.pad(y16, (0, 8000 - len(y16)))
    with torch.no_grad(): return float(get_utmos()(torch.tensor(y16)[None].to(dev), 16000).item())
VOICED = None
def load(p, sr_out=22050):
    y, sr = sf.read(p, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    if sr != sr_out:
        from math import gcd
        g = gcd(sr, sr_out); y = resample_poly(y, sr_out // g, sr // g).astype(np.float32)
    return y
def frames(y, n):
    k = max(1, (len(y) - n) // (n // 2) + 1); idx = np.arange(n)[None] + (n // 2) * np.arange(k)[:, None]; return y[np.minimum(idx, len(y) - 1)]
def measure(y, sr=22050):
    pk = np.abs(y).max() + 1e-9; n = int(0.01 * sr)
    fr = frames(y, n); lv = 20 * np.log10(np.sqrt((fr ** 2).mean(1) + 1e-14) + 1e-9)
    act = lv > lv.max() - 30; arms = 20 * np.log10(np.sqrt((y[np.repeat(act, n // 2)[:len(y)] if False else slice(None)] ** 2).mean()) + 1e-9) if False else lv[act].mean()
    floor = float(np.percentile(lv, 10) - arms); ne = int(0.03 * sr)
    edge = float(20 * np.log10(np.sqrt(np.mean(np.concatenate([y[:ne], y[-ne:]]) ** 2)) + 1e-9) - arms)
    hb = sosfilt(butter(4, [6000, 10900], "bandpass", fs=sr, output="sos"), y); fh = frames(hb, n); hl = 20 * np.log10(np.sqrt((fh ** 2).mean(1) + 1e-14) + 1e-9)
    q = lv <= np.percentile(lv, 30); hiss = float(hl[q].mean() - arms)
    hnr = float("nan"); h4 = float("nan")
    try:
        snd = parselmouth.Sound(y.astype(np.float64), sr); h = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=70); v = h.values[0]; v = v[v > -100]
        pit = snd.to_pitch_ac(time_step=0.01, pitch_floor=70, pitch_ceiling=500); vf = np.array([pit.get_value_at_time(t) for t in np.arange(0, snd.duration, 0.01)]); vf = np.isfinite(vf) & (vf > 0)
        if vf.mean() > 0.5 and len(v):
            hnr = float(np.mean(v[v > 0])) if (v > 0).any() else float("nan")
            lo = sosfilt(butter(4, [100, 4000], "bandpass", fs=sr, output="sos"), y); hi = sosfilt(butter(4, [4000, 8000], "bandpass", fs=sr, output="sos"), y)
            h4 = float(10 * np.log10((hi[act.repeat(n // 2)[:len(y)] if len(act.repeat(n // 2)) >= len(y) else slice(None)] ** 2).mean() / ((lo ** 2).mean() + 1e-12) + 1e-12)) if False else float(10 * np.log10((hi ** 2).mean() / ((lo ** 2).mean() + 1e-12) + 1e-12))
    except Exception: pass
    return floor, edge, hiss, hnr, h4
if __name__ == "__main__":
    rows = [json.loads(l) for l in open(sys.argv[1])]; out = open(sys.argv[2], "w")
    with torch.no_grad():
        for r in rows:
            y = load(r["path"]); u = utmos_of(y)
            fl, ed, hi, hn, h4 = measure(y)
            out.write(json.dumps({**{k: r[k] for k in ("row", "sid", "path")}, "utmos": u, "floor_db": fl, "edge_db": ed, "hiss_db": hi, "hnr": hn, "h4": h4, "dur": len(y) / 22050, "peak": float(np.abs(y).max())}) + "\n")

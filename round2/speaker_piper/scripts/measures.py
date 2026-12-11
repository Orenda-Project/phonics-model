"""Signal measures for one isolated-sound clip. Used by diagnose.py and score_run.py (venv-a on spark).
All measures are plain signal facts. None of them says a sound is right."""
import numpy as np, librosa, parselmouth
from parselmouth.praat import call

SR = 22050

def load(path, sr=SR):
    import soundfile as sf
    y, s = sf.read(path, dtype="float32")
    if y.ndim > 1: y = y.mean(1)
    if s != sr: y = librosa.resample(y, orig_sr=s, target_sr=sr)
    return y

def active_span(y, sr=SR, thr_db=-30.0):
    """first and last sample where the 10 ms RMS envelope is within thr_db of its peak."""
    h = int(0.010 * sr)
    n = len(y) // h
    if n < 3: return 0, len(y)
    e = np.sqrt((y[:n * h].reshape(n, h) ** 2).mean(1) + 1e-12)
    db = 20 * np.log10(e / (e.max() + 1e-12) + 1e-12)
    idx = np.where(db > thr_db)[0]
    if len(idx) == 0: return 0, len(y)
    return idx[0] * h, (idx[-1] + 1) * h

def env_db(y, sr=SR, hop=0.010):
    h = int(hop * sr); n = len(y) // h
    e = np.sqrt((y[:n * h].reshape(n, h) ** 2).mean(1) + 1e-12)
    return 20 * np.log10(e + 1e-12)

def measure(y, sr=SR):
    out = {}
    y = np.asarray(y, dtype=np.float32)
    out["total_s"] = len(y) / sr
    out["peak"] = float(np.abs(y).max())
    out["clip_frac"] = float((np.abs(y) > 0.985).mean())
    a, b = active_span(y, sr)
    out["lead_s"] = a / sr; out["tail_s"] = (len(y) - b) / sr
    out["dur"] = (b - a) / sr
    z = y[a:b] if b - a > 400 else y
    # loudness
    out["rms_db"] = float(20 * np.log10(np.sqrt((z ** 2).mean()) + 1e-9))
    # envelope shape in the active part
    e = env_db(z, sr); 
    if len(e) >= 4:
        pk = int(np.argmax(e)); out["peak_pos"] = pk / len(e)
        up = np.where(e > e.max() - 20)[0]
        out["attack_s"] = float(max(pk - up[0], 0) * 0.01)       # from -20 dB point to peak
        dn = np.where(e[pk:] < e.max() - 20)[0]
        out["decay_s"] = float((dn[0] if len(dn) else len(e) - pk) * 0.01)  # from peak to -20 dB
        out["env_std_db"] = float(e[e > e.max() - 30].std())
    # spectrum
    S = np.abs(librosa.stft(z if len(z) > 1024 else np.pad(z, (0, 1024 - len(z))), n_fft=1024, hop_length=256)) ** 2
    f = librosa.fft_frequencies(sr=sr, n_fft=1024)
    P = S.sum(1) + 1e-12
    out["cog_hz"] = float((f * P).sum() / P.sum())
    out["hi4k"] = float(P[f >= 4000].sum() / P.sum())
    out["hi6k"] = float(P[f >= 6000].sum() / P.sum())
    out["lo1k"] = float(P[f < 1000].sum() / P.sum())
    out["flat"] = float(np.mean(librosa.feature.spectral_flatness(S=np.sqrt(S) + 1e-9)))
    # Praat: voicing, HNR, formants
    try:
        snd = parselmouth.Sound(z, sampling_frequency=sr)
        pit = snd.to_pitch_ac(time_step=0.01, pitch_floor=70, pitch_ceiling=500, voicing_threshold=0.45)
        f0 = pit.selected_array["frequency"]
        out["voiced_frac"] = float((f0 > 0).mean()) if len(f0) else 0.0
        out["f0_med"] = float(np.median(f0[f0 > 0])) if (f0 > 0).any() else 0.0
        hnr = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=70)
        h = hnr.values[0]; h = h[h > -100]
        out["hnr_db"] = float(np.median(h)) if len(h) else -20.0
        out["hnr_p90"] = float(np.percentile(h, 90)) if len(h) else -20.0
        fm = snd.to_formant_burg(time_step=0.01, max_number_of_formants=5, maximum_formant=5500 if out["f0_med"] > 160 else 5000)
        t0, t1 = fm.xmin + 0.25 * (fm.xmax - fm.xmin), fm.xmin + 0.75 * (fm.xmax - fm.xmin)
        ts = np.linspace(t0, t1, 12)
        for k in (1, 2, 3):
            v = [fm.get_value_at_time(k, t) for t in ts]; v = [x for x in v if x == x]
            out[f"F{k}"] = float(np.median(v)) if v else float("nan")
    except Exception as ex:
        out["praat_err"] = str(ex)[:60]
    # burst / release for stops: ratio of peak to the 50-150 ms after the loudest onset; zero-crossing in first 30 ms
    seg = z[: int(0.03 * sr)]
    out["onset_zcr"] = float(((seg[:-1] * seg[1:]) < 0).mean()) if len(seg) > 2 else 0.0
    out["onset_click"] = float(np.abs(np.diff(z[: int(0.01 * sr)])).max() / (np.abs(z).max() + 1e-9)) if len(z) > 300 else 0.0
    return out

def mfcc_seq(y, sr=SR):
    a, b = active_span(y, sr, -35.0)
    z = y[a:b] if b - a > 1024 else y
    m = librosa.feature.mfcc(y=z, sr=sr, n_mfcc=13, n_fft=1024, hop_length=256, n_mels=40)
    m = m[1:]  # drop c0
    return m - 0.0

def mcd(m1, m2):
    """mel-cepstral distortion (dB) after DTW; m: (12, T)."""
    D, wp = librosa.sequence.dtw(X=m1, Y=m2, metric="euclidean")
    wp = wp[::-1]
    d = np.sqrt(((m1[:, wp[:, 0]] - m2[:, wp[:, 1]]) ** 2).sum(0))
    return float(10 * np.sqrt(2) / np.log(10) * d.mean())

KEYS = ["dur", "lead_s", "tail_s", "attack_s", "decay_s", "peak_pos", "cog_hz", "hi4k", "hi6k", "flat", "voiced_frac", "hnr_db", "F1", "F2", "rms_db", "peak", "onset_click"]

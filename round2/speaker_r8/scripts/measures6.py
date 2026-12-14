"""Round 6 'flatness' and pitch-micro-variation measures (MACHINE numbers).  Importable (flat_measures(y), pitch_measures(y)) or
 python -I measures6.py clips.jsonl out.jsonl      rows need: row, sid, path
Mel = 128-band log-mel, n_fft 2048, hop 256 (not the 80-mel our models use). dB = 8.686 * ln. Active frames = frame level within 30 dB of the peak frame.
 gv_t   : global variance in time = mean over bands of the std (dB) of the band level across active frames. Lower = flatter, more smeared in time.
 flux   : mean |frame to frame change| (dB) of the band levels, active frames. Lower = more smeared.
 fine_f : harmonic / fine structure depth = std across bands 0-70 (below ~3.5 kHz) of (dB-mel minus its 7-band moving average), mean over active frames. Lower = smoother spectrum.
 crest_f: mean over active frames of (max - median) of the dB-mel across bands (peakiness of the spectrum).
 f0_std_c / f0_micro_c / f0_res_c / jitter / shimmer : Praat F0 (5 ms): std of cents; median |change| of cents per 5 ms; std of the cents residual after a 7-frame (35 ms) moving average; jitter local; shimmer local. NaN if fewer than 12 voiced frames."""
import sys, json, numpy as np, soundfile as sf, librosa, parselmouth
from parselmouth.praat import call
from scipy.ndimage import uniform_filter1d
SR = 22050; _FB = librosa.filters.mel(sr=SR, n_fft=2048, n_mels=128, fmin=0, fmax=11025)
def rd(p):
    y, sr = sf.read(p, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    return librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y
def dbmel(y):
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=256, window="hann", center=True, pad_mode="reflect"))
    return 8.686 * np.log(np.maximum(_FB @ S, 1e-5))
def flat_measures(y, M=None):
    M = dbmel(y) if M is None else M
    lev = 20 * np.log10(np.maximum(np.exp(M / 8.686).sum(0), 1e-9)); act = lev > lev.max() - 30
    out = dict(n_act=int(act.sum()))
    if act.sum() < 4: return out
    A = M[:, act]
    out["gv_t"] = float(A.std(1).mean()); out["flux"] = float(np.abs(np.diff(A, axis=1)).mean())
    lo = A[:71]; fine = lo - uniform_filter1d(lo, 7, axis=0, mode="nearest"); out["fine_f"] = float(fine.std(0).mean())
    out["crest_f"] = float((A.max(0) - np.median(A, 0)).mean())
    return out
def pitch_measures(y):
    out = {}
    try:
        s = parselmouth.Sound(y.astype(np.float64), SR); p = s.to_pitch_ac(time_step=0.005, pitch_floor=70, pitch_ceiling=500); f = p.selected_array["frequency"]; v = f > 0
        if v.sum() < 12: return out
        c = np.where(v, 1200 * np.log2(np.where(v, f, 1) / np.median(f[v])), np.nan); out["f0_std_c"] = float(np.nanstd(c))
        # runs of voiced frames, residual from a 7-frame moving average, micro change
        res, dl = [], []; i = 0
        while i < len(v):
            if not v[i]: i += 1; continue
            j = i
            while j < len(v) and v[j]: j += 1
            seg = c[i:j]
            if len(seg) >= 9: res.append(seg - uniform_filter1d(seg, 7, mode="nearest")); dl.append(np.abs(np.diff(seg)))
            i = j
        if res: out["f0_res_c"] = float(np.std(np.concatenate(res))); out["f0_micro_c"] = float(np.median(np.concatenate(dl)))
        pp = call(s, "To PointProcess (periodic, cc)", 70, 500)
        if call(pp, "Get number of points") > 6:
            out["jitter"] = float(call(pp, "Get jitter (local)", 0, 0, 0.0001, 0.02, 1.3)); out["shimmer"] = float(call([s, pp], "Get shimmer (local)", 0, 0, 0.0001, 0.02, 1.3, 1.6))
    except Exception as e: out["perr"] = str(e)[:50]
    return out
if __name__ == "__main__":
    import os; sys.path.insert(0, os.path.expanduser("~/kamal/phonics-model/round2/speaker_r4/scripts")); import quality as Q
    out = open(sys.argv[2], "w")
    for l in open(sys.argv[1]):
        r = json.loads(l); y = rd(r["path"]); m = {k: r[k] for k in ("row", "sid", "path") if k in r}; m.update(flat_measures(y)); m.update(pitch_measures(y)); fl, ed, hi, hn, h4 = Q.measure(y); m.update(floor_db=fl, hiss_db=hi, hnr=hn, h4=h4, dur=len(y) / SR); out.write(json.dumps(m) + "\n")

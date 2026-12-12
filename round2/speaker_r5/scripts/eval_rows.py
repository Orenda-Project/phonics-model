"""Per-clip measures of a candidate row against the real clip it came from (copy-synthesis) or alone (speaker rows).
 python -I eval_rows.py res/clips_cp_X.jsonl res/m_cp_X.jsonl     (TORCH_HOME=round2/speaker_r4/torchhub)   rows need: row, sid, path, ref (optional)
Measures
 mel_l1   : mean |ln mel128(n_fft 2048) difference| over frames where the real clip is within 50 dB of its peak (a mel NOT used by any of our models)
 mrstft   : multi-resolution STFT distance to the real clip
 f0_cents : RMS F0 error in cents on frames both clips call voiced (Praat); vuv_err = share of active frames where voicing differs
 uv_per   : buzz measure 1: mean periodicity (max normalised autocorrelation, lags 2-14 ms, 25 ms frames, high-passed 1 kHz) over frames the REAL clip calls unvoiced and that are active. Noise is ~0.1-0.3, a buzz is higher.
 h4       : buzz measure 2 (round 4): 4-8 kHz level vs 0-4 kHz in voiced clips
 hnr, floor_db, edge_db, hiss_db : round 4 numbers (periodicity of voiced parts, noise floor in silence)
 utmos / dn_sig / dn_bak / dn_ovr : UTMOS22 and DNSMOS P.835 (clip wrapped to 9 s); both weak on isolated sounds: relative only."""
import os, sys, json, numpy as np, soundfile as sf, torch, parselmouth, librosa
R = os.path.expanduser("~/kamal/phonics-model"); H = f"{R}/round2/speaker_r5"
sys.path.insert(0, f"{R}/round2/speaker_r4/scripts"); import quality as Q
from scipy.signal import butter, sosfilt, resample_poly
from scipy.signal import correlate
dev = "cuda"; SR = 22050
import onnxruntime as ort
_dn = ort.InferenceSession(f"{H}/dnsmos/sig_bak_ovr.onnx", providers=["CPUExecutionProvider"])
P_SIG = np.poly1d([-0.08397278, 1.22083953, 0.0052439]); P_BAK = np.poly1d([-0.13166888, 1.60915514, -0.39604546]); P_OVR = np.poly1d([-0.06766283, 1.11546468, 0.04602535])
def dnsmos(y):
    y16 = resample_poly(y, 16000, SR).astype(np.float32); n = 144160
    if len(y16) < n: y16 = np.pad(y16, (0, n - len(y16)), "wrap")
    y16 = y16[:n]; o = _dn.run(None, {"input_1": y16[None]})[0][0]
    return float(P_SIG(o[0])), float(P_BAK(o[1])), float(P_OVR(o[2]))
_fb = torch.tensor(librosa.filters.mel(sr=SR, n_fft=2048, n_mels=128, fmin=0, fmax=11025), dtype=torch.float32); _win = torch.hann_window(2048)
def mel128(y):
    S = torch.stft(torch.tensor(y), 2048, 256, 2048, _win, center=True, pad_mode="reflect", return_complex=True)
    return torch.log(torch.clamp(_fb @ (S.real ** 2 + S.imag ** 2 + 1e-9).sqrt(), min=1e-5)).numpy()
def pitch(y):
    snd = parselmouth.Sound(y.astype(np.float64), SR); p = snd.to_pitch_ac(time_step=0.01, pitch_floor=70, pitch_ceiling=500)
    return np.array([p.get_value_at_time(t) for t in np.arange(0, snd.duration, 0.01)])
def lvl(y, n=221):
    k = max(1, (len(y) - n) // n + 1); fr = y[:k * n].reshape(k, n); return 20 * np.log10(np.sqrt((fr ** 2).mean(1)) + 1e-9)
def uv_periodicity(y, uvmask_10ms):
    hp = sosfilt(butter(4, 1000, "highpass", fs=SR, output="sos"), y); n = int(0.025 * SR); lo, hi = int(0.002 * SR), int(0.014 * SR); out = []
    lv = 20 * np.log10(np.abs(hp).max() + 1e-9)
    for i, u in enumerate(uvmask_10ms):
        if not u: continue
        s = int(i * 0.01 * SR); seg = hp[s:s + n]
        if len(seg) < n or 20 * np.log10(np.sqrt((seg ** 2).mean()) + 1e-9) < lv - 35: continue
        seg = seg - seg.mean(); ac = correlate(seg, seg, "full")[len(seg) - 1:]; ac = ac / (ac[0] + 1e-12); out.append(ac[lo:hi].max())
    return float(np.mean(out)) if len(out) >= 3 else float("nan")
def rd(p):
    y, sr = sf.read(p, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    return librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y
if __name__ == "__main__":
    rows = [json.loads(l) for l in open(sys.argv[1])]; out = open(sys.argv[2], "w")
    for r in rows:
        y = rd(r["path"]); m = {k: r[k] for k in ("row", "sid", "path", "grp", "t1", "id") if k in r}
        fl, ed, hi, hn, h4 = Q.measure(y); m.update(floor_db=fl, edge_db=ed, hiss_db=hi, hnr=hn, h4=h4, dur=len(y) / SR)
        with torch.no_grad(): m["utmos"] = Q.utmos_of(y)
        m["dn_sig"], m["dn_bak"], m["dn_ovr"] = dnsmos(y)
        pr = None
        try:
            pf = pitch(y); vf = np.isfinite(pf) & (pf > 0)
            if r.get("ref"):
                x = rd(r["ref"]); x = x[:len(y)] if len(x) >= len(y) else np.pad(x, (0, len(y) - len(x)))
                a = mel128(x); b = mel128(y); k = min(a.shape[1], b.shape[1]); a, b = a[:, :k], b[:, :k]; keep = a.max(0) > a.max() - 50 / 8.686 * 1.0 * 1.0 - 0 if False else (a.max(0) > a.max(0).max() - 5.76)
                m["mel_l1"] = float(np.abs(a - b)[:, keep].mean()) if keep.any() else float("nan")
                import torch as T; sys.path.insert(0, f"{R}/round2/speaker_tiny"); from common import mr_stft
                t1, t2 = T.tensor(y)[None], T.tensor(x)[None]; m["mrstft"] = float(mr_stft(t1, t2))
                px = pitch(x); vx = np.isfinite(px) & (px > 0); n = min(len(pf), len(px)); both = vf[:n] & vx[:n]
                m["f0_cents"] = float(np.sqrt(np.mean((1200 * np.log2(pf[:n][both] / px[:n][both])) ** 2))) if both.sum() >= 3 else float("nan")
                lx = lvl(x, 221); act = np.repeat(lx > lx.max() - 35, 1)[:n] if len(lx) >= n else np.ones(n, bool)
                m["vuv_err"] = float(np.mean((vf[:n] != vx[:n])[np.arange(n) < len(act)][act[:n]])) if act[:n].any() else float("nan")
                m["uv_per"] = uv_periodicity(y, ~vx); m["uv_per_ref"] = uv_periodicity(x, ~vx)
            else:
                m["uv_per"] = uv_periodicity(y, ~vf)
        except Exception as e: m["err"] = str(e)[:80]
        out.write(json.dumps(m) + "\n")
    out.close()

"""Heavy 'any voice, any microphone' augmentation, numpy, 16 kHz mono. Every function takes and returns float32 arrays."""
import numpy as np, scipy.signal as ss
from fractions import Fraction
SR = 16000
def rs_speed(x, f):
    """play back f times faster: pitch AND formants go up by f (child-like for f>1), duration / f."""
    fr = Fraction(f).limit_denominator(24)
    return ss.resample_poly(x, fr.denominator, fr.numerator).astype(np.float32)
def formant_warp(x, alpha, nfft=512, hop=128, q=36):
    """move the spectral envelope (formants) by alpha along frequency, keeping pitch (cepstral envelope warp). alpha>1 = shorter vocal tract."""
    if len(x) < nfft: return x
    _, _, X = ss.stft(x, SR, nperseg=nfft, noverlap=nfft - hop, boundary="zeros", padded=True)
    mag = np.abs(X) + 1e-6; lm = np.log(mag)
    cep = np.fft.irfft(lm, axis=0); lift = np.zeros_like(cep); lift[:q] = cep[:q]; lift[-q + 1:] = cep[-q + 1:]
    env = np.fft.rfft(lift, axis=0).real
    k = np.arange(env.shape[0]); src = np.clip(k / alpha, 0, env.shape[0] - 1)
    envw = np.stack([np.interp(src, k, env[:, t]) for t in range(env.shape[1])], 1)
    X2 = X * np.exp(envw - env)
    _, y = ss.istft(X2, SR, nperseg=nfft, noverlap=nfft - hop, boundary=True)
    return y[:len(x)].astype(np.float32) if len(y) >= len(x) else np.pad(y, (0, len(x) - len(y))).astype(np.float32)
def tempo(x, r):
    import librosa
    if len(x) < 2048: return x
    return librosa.effects.time_stretch(x, rate=r).astype(np.float32)
def pitch_semitones(x, st):
    import librosa
    if len(x) < 2048: return x
    r = 2 ** (st / 12.0)
    return rs_speed(tempo(x, 1.0 / r), r)
def reverb(x, rng):
    rt60 = rng.uniform(0.1, 0.8); n = int(rt60 * SR)
    t = np.arange(n) / SR; ir = rng.standard_normal(n) * np.exp(-6.9 * t / rt60); ir[0] = 1.0
    ir = ir / np.abs(ir).sum() * rng.uniform(0.3, 1.0) * 4
    wet = ss.fftconvolve(x, ir)[:len(x)]
    d = rng.uniform(0.2, 0.9); return (x * (1 - d) + wet * d).astype(np.float32)
def coloured_noise(n, rng):
    w = rng.standard_normal(n); F = np.fft.rfft(w); f = np.arange(len(F)) + 1.0
    F = F / f ** (rng.uniform(0, 1.2) / 2); y = np.fft.irfft(F, n); return (y / (y.std() + 1e-9)).astype(np.float32)
def add_noise(x, rng):
    snr = rng.uniform(5, 35); n = coloured_noise(len(x), rng); p = np.mean(x ** 2) + 1e-10
    return (x + n * np.sqrt(p / 10 ** (snr / 10))).astype(np.float32)
def bandlimit(x, rng):
    c = rng.integers(0, 4)
    if c == 0: b, a = ss.butter(4, [300, 3400], "bandpass", fs=SR)
    elif c == 1: b, a = ss.butter(6, 4000, "low", fs=SR)
    elif c == 2: b, a = ss.butter(4, [120, 6000], "bandpass", fs=SR)
    else: b, a = ss.butter(2, rng.uniform(120, 400), "high", fs=SR)
    return ss.lfilter(b, a, x).astype(np.float32)
def clip(x, rng):
    g = rng.uniform(2, 10); return np.clip(x * g / (np.abs(x).max() + 1e-9), -1, 1).astype(np.float32)
def augment(x, rng, strength=1.0):
    """random chain; returns a new array. strength scales every probability."""
    P = lambda p: rng.random() < p * strength
    if P(0.5):   # child-like: pitch and formants together
        x = rs_speed(x, float(np.exp(rng.uniform(np.log(0.8), np.log(1.4)))))
    if P(0.4): x = formant_warp(x, float(np.exp(rng.uniform(np.log(0.82), np.log(1.25)))))
    if P(0.25): x = pitch_semitones(x, rng.uniform(-5, 7))
    if P(0.3): x = tempo(x, rng.uniform(0.85, 1.25))
    if P(0.3): x = reverb(x, rng)
    if P(0.35): x = bandlimit(x, rng)
    if P(0.6): x = add_noise(x, rng)
    if P(0.12): x = clip(x, rng)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x.astype(np.float32)

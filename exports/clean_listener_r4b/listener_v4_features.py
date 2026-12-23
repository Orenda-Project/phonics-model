"""Listener v4 tiny model: exact input features in plain numpy (copy this into the app; no other dependency).
prepare(y) : y = mono float32 waveform at 16 kHz (any gain)  ->  log-mel array [64, 98] float32 for the ONNX input `logmel` (shape [1, 1, 64, 98]).
Steps: peak-normalise to 0.9; trim leading/trailing silence (-40 dB below the loudest 10 ms frame, 30 ms margin kept); zero mean and unit variance;
       cut to 1.0 s around the loudest part (or put the clip in the middle of 1.0 s of zeros); 25 ms Hann frames every 10 ms (98 frames); 512-point FFT power;
       64 triangular mel filters (HTK scale, 50 to 8000 Hz); natural log of (mel energy + 1e-6); subtract each band's mean over the 98 frames.
The ONNX model accepts any number of frames T (the time axis is dynamic) but it was trained with 98 (1.0 s): always send 98."""
import numpy as np
SR, NFFT, WIN, HOP, NMEL, FMIN, FMAX, W = 16000, 512, 400, 160, 64, 50.0, 8000.0, 16000

def _mel_matrix():
    h2m = lambda f: 2595.0 * np.log10(1.0 + f / 700.0); m2h = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
    pts = m2h(np.linspace(h2m(FMIN), h2m(FMAX), NMEL + 2)); fr = np.arange(NFFT // 2 + 1) * SR / NFFT
    M = np.zeros((NMEL, NFFT // 2 + 1), np.float32)
    for i in range(NMEL):
        l, c, r = pts[i], pts[i + 1], pts[i + 2]; M[i] = np.maximum(0, np.minimum((fr - l) / (c - l), (r - fr) / (r - c)))
    return M
_MEL = _mel_matrix(); _HANN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN) / WIN)).astype(np.float32)

def trim(y):
    y = np.asarray(y, np.float32); y = y / (np.abs(y).max() + 1e-9) * 0.9; n = len(y) // 160
    if n > 2:
        e = 20 * np.log10(np.sqrt((y[:n * 160].reshape(n, 160) ** 2).mean(1)) + 1e-9); idx = np.where(e > e.max() - 40)[0]
        y = y[max(0, idx[0] * 160 - 480): min(len(y), (idx[-1] + 1) * 160 + 480)]
    return y[:2 * SR]

def window(x):
    x = np.asarray(x, np.float32); x = x - x.mean(); x = x / (x.std() + 1e-7)
    if len(x) > W:
        n = len(x) // 160; e = (x[:n * 160].reshape(n, 160) ** 2).mean(1)
        k = np.convolve(e, np.ones(max(1, W // 160 // 2)), "same").argmax() * 160 + 80
        s = int(np.clip(k - W // 2, 0, len(x) - W)); x = x[s:s + W]
    off = (W - len(x)) // 2; out = np.zeros(W, np.float32); out[off:off + len(x)] = x; return out

def logmel(w):
    n = 1 + (len(w) - WIN) // HOP
    fr = np.stack([w[i * HOP:i * HOP + WIN] * _HANN for i in range(n)])
    S = np.abs(np.fft.rfft(fr, NFFT, axis=1)) ** 2
    m = np.log(S @ _MEL.T + 1e-6).T.astype(np.float32)
    return m - m.mean(1, keepdims=True)

def prepare(y):
    y = trim(y)
    if len(y) < 4800: y = np.pad(y, (0, 4800 - len(y)))     # at least 0.3 s, like training
    return logmel(window(y))

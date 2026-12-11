"""Round 2 listener: clip loading, augmentation, frozen-encoder embeddings (WavLM-base-plus, wav2vec2-base, HuBERT-base).
Audio rule everywhere: mono 16 kHz, peak-normalised to 0.9, silence trimmed (-40 dB from peak, 30 ms margin), padded to >= 0.3 s, cut to <= 2.0 s."""
import os, hashlib, json
import numpy as np
SR = 16000
ENCODERS = {"wavlm": "microsoft/wavlm-base-plus", "wav2vec2": "facebook/wav2vec2-base", "hubert": "facebook/hubert-base-ls960"}
MAXLEN = int(2.0 * SR)

def prep(y):
    y = np.asarray(y, dtype=np.float32)
    pk = np.abs(y).max() + 1e-9
    y = y / pk * 0.9
    hop = 160; n = len(y) // hop
    if n > 2:
        e = 20 * np.log10(np.sqrt((y[:n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9)
        idx = np.where(e > e.max() - 40)[0]
        a, b = max(0, idx[0] * hop - 480), min(len(y), (idx[-1] + 1) * hop + 480)
        y = y[a:b]
    if len(y) < int(0.3 * SR):
        y = np.pad(y, (0, int(0.3 * SR) - len(y)))
    return y[:MAXLEN].astype(np.float32)

def load16(path):
    import soundfile as sf, librosa
    y, sr = sf.read(path, dtype="float32", always_2d=True)
    y = y.mean(1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return prep(y)

def augment(y, rng):
    """Small pitch / tempo shifts, room reverb, room noise, phone-mic band limit, level change. Output prepped."""
    import librosa
    from scipy import signal
    y = y.astype(np.float32)
    r = rng.random()
    if r < 0.35:   # child-like / other-speaker voice: pitch AND formants move together (alpha > 1 = shorter vocal tract)
        al = float(rng.uniform(0.8, 1.4))
        y = librosa.resample(y, orig_sr=SR, target_sr=int(SR / al))      # played back at SR: pitch and formants x al, duration / al
        y = librosa.effects.time_stretch(y, rate=al)                      # restore the duration
        if rng.random() < 0.4:                                            # formant-only change: take the pitch back partly
            y = librosa.effects.pitch_shift(y, sr=SR, n_steps=float(-12 * np.log2(al) * rng.uniform(0.3, 1.0)))
    elif r < 0.7:
        y = librosa.effects.pitch_shift(y, sr=SR, n_steps=float(rng.uniform(-4.0, 6.0)))
    if rng.random() < 0.5:
        y = librosa.effects.time_stretch(y, rate=float(rng.uniform(0.9, 1.1)))
    if rng.random() < 0.4:  # synthetic room: exponentially decaying noise impulse response
        rt = rng.uniform(0.1, 0.5); n = int(rt * SR)
        ir = rng.standard_normal(n) * np.exp(-6.9 * np.arange(n) / n); ir[0] = 1.0
        ir *= rng.uniform(0.05, 0.3) * np.r_[1.0, np.ones(n - 1)] if False else 1.0
        wet = signal.fftconvolve(y, ir * rng.uniform(0.03, 0.2))[: len(y)]
        y = y + wet
    if rng.random() < 0.4:  # phone / cheap mic band limit
        k = rng.integers(0, 3)
        if k == 0:
            sos = signal.butter(4, [300, 3400], btype="band", fs=SR, output="sos")
        elif k == 1:
            sos = signal.butter(4, 4000, btype="low", fs=SR, output="sos")
        else:
            sos = signal.butter(2, [120, 6000], btype="band", fs=SR, output="sos")
        y = signal.sosfilt(sos, y).astype(np.float32)
        if rng.random() < 0.3:
            y = np.tanh(y * rng.uniform(1.5, 4.0)).astype(np.float32)
    # level change then a fixed noise floor: lower level = lower SNR
    gain_db = rng.uniform(-20, 6)
    y = y * (10 ** (gain_db / 20))
    if rng.random() < 0.8:
        snr = rng.uniform(10, 35)
        col = rng.random()
        nz = rng.standard_normal(len(y)).astype(np.float32)
        if col < 0.5:  # coloured (room hum / fan): low-pass the noise
            nz = signal.lfilter([1.0], [1.0, -0.9], nz).astype(np.float32)
        ref = 0.9 * 10 ** (min(gain_db, 0) / 20) / 3.0
        y = y + nz / (nz.std() + 1e-9) * (ref / 10 ** (snr / 20))
    if rng.random() < 0.3:   # clip is NOT trimmed: leading silence, late start, trailing silence (as it comes from a microphone)
        y = np.clip(y, -1, 1).astype(np.float32)
        lead, trail = int(rng.uniform(0, 0.6) * SR), int(rng.uniform(0, 0.5) * SR)
        fl = 0.003 * rng.standard_normal(lead + len(y) + trail).astype(np.float32)
        fl[lead:lead + len(y)] += y
        y = fl / (np.abs(fl).max() + 1e-9) * 0.9
        if len(y) < int(0.3 * SR): y = np.pad(y, (0, int(0.3 * SR) - len(y)))
        return y[:MAXLEN].astype(np.float32)
    if rng.random() < 0.15:  # hard clipping (loud input)
        y = np.clip(y * rng.uniform(2, 6), -1, 1).astype(np.float32)
    return prep(y)

class Embedder:
    """-> float16 array [n_layers+1, 2*D] (per-layer mean and std over time) from a prepped 16 kHz clip."""
    def __init__(self, name, device=None):
        import torch
        from transformers import AutoModel
        self.t = torch
        self.name = name
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.m = AutoModel.from_pretrained(ENCODERS[name]).to(self.dev).eval()
    def __call__(self, y16):
        t = self.t
        with t.no_grad():
            x = t.from_numpy(y16)[None].to(self.dev)
            x = (x - x.mean()) / (x.std() + 1e-7)
            hs = self.m(x, output_hidden_states=True).hidden_states
            h = t.stack([h[0] for h in hs])
            out = t.cat([h.mean(1), h.std(1)], dim=-1)
        return out.float().cpu().numpy().astype(np.float16)

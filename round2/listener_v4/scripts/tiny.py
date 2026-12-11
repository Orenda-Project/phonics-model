"""listener v4 tiny model: log-mel features (numpy reference + identical torch version for training) and the small CNN."""
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
SR, NFFT, WIN, HOP, NMEL, FMIN, FMAX, W = 16000, 512, 400, 160, 64, 50.0, 8000.0, 16000

def hz2mel(f): return 2595.0 * np.log10(1.0 + f / 700.0)
def mel2hz(m): return 700.0 * (10.0 ** (m / 2595.0) - 1.0)
def mel_matrix():
    """[NMEL, NFFT//2+1] triangular HTK mel filters, area not normalised (peak 1)."""
    pts = mel2hz(np.linspace(hz2mel(FMIN), hz2mel(FMAX), NMEL + 2)); fr = np.arange(NFFT // 2 + 1) * SR / NFFT
    M = np.zeros((NMEL, NFFT // 2 + 1), np.float32)
    for i in range(NMEL):
        l, c, r = pts[i], pts[i + 1], pts[i + 2]
        M[i] = np.maximum(0, np.minimum((fr - l) / (c - l), (r - fr) / (r - c)))
    return M
MEL = mel_matrix(); HANN = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(WIN) / WIN)).astype(np.float32)   # periodic Hann

def fit_window_np(x):
    """normalise (zero mean, unit variance), crop to 1.0 s around the loudest part or centre in 1.0 s with zeros."""
    x = np.asarray(x, np.float32); x = x - x.mean(); x = x / (x.std() + 1e-7)
    if len(x) > W:
        hop = 160; n = len(x) // hop; e = (x[:n * hop].reshape(n, hop) ** 2).mean(1)
        k = np.convolve(e, np.ones(max(1, W // hop // 2)), "same").argmax() * hop + hop // 2
        s = int(np.clip(k - W // 2, 0, len(x) - W)); x = x[s:s + W]
    off = (W - len(x)) // 2; out = np.zeros(W, np.float32); out[off:off + len(x)] = x; return out

def logmel_np(w):
    """w: [W] float32 window (output of fit_window_np). returns [NMEL, 98] float32 log-mel, per-band mean removed over frames. frames = 1 + (16000-400)//160 = 98."""
    n = 1 + (len(w) - WIN) // HOP
    fr = np.stack([w[i * HOP:i * HOP + WIN] * HANN for i in range(n)])               # [n, 400]
    S = np.abs(np.fft.rfft(fr, NFFT, axis=1)) ** 2                                   # [n, 257] power
    m = np.log(S @ MEL.T + 1e-6).T.astype(np.float32)                                # [64, n]
    return m - m.mean(1, keepdims=True)

class LogMelTorch(nn.Module):
    """same maths as logmel_np on [B, W] windows (torch, differentiable not needed)."""
    def __init__(self):
        super().__init__(); self.register_buffer("hann", torch.from_numpy(HANN)); self.register_buffer("mel", torch.from_numpy(MEL))
    def forward(self, w):
        fr = w.unfold(1, WIN, HOP) * self.hann                                       # [B, n, 400]
        S = torch.fft.rfft(fr, NFFT, dim=-1).abs() ** 2
        m = torch.log(S @ self.mel.T + 1e-6).transpose(1, 2)                         # [B, 64, n]
        return m - m.mean(2, keepdim=True)

def dw(cin, cout, stride):
    return nn.Sequential(nn.Conv2d(cin, cin, 3, stride, 1, groups=cin, bias=False), nn.BatchNorm2d(cin), nn.ReLU(), nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU())
class TinyNet(nn.Module):
    """input [B, 1, 64, T] log-mel (T any, trained with 98). output [B, 48] logits. conv stem + 5 depthwise-separable blocks + mean/max pooling over time + MLP."""
    def __init__(self, c=(32, 64, 96, 128, 160, 192), hid=256):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(1, c[0], 3, (2, 1), 1, bias=False), nn.BatchNorm2d(c[0]), nn.ReLU())
        strides = [(2, 1), (1, 2), (2, 1), (1, 2), (2, 1)]
        self.blocks = nn.Sequential(*[dw(c[i], c[i + 1], strides[i]) for i in range(5)])
        self.fc = nn.Sequential(nn.Linear(2 * c[-1] * 2, hid), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hid, 48))
    def forward(self, x):
        h = self.blocks(self.stem(x))                                                # [B, C, F', T']
        h = h.mean(2) if False else torch.cat([h.mean(2), h.amax(2)], 1)             # pool frequency: [B, 2C, T']
        h = torch.cat([h.mean(2), h.amax(2)], 1)                                     # pool time:      [B, 4C]
        return self.fc(h)

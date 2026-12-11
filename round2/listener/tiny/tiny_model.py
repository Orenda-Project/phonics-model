"""Tiny on-device listener network (same class as in train_tiny.py, importable without training)."""
import torch, torch.nn as nn, torch.nn.functional as F, torchaudio

class Tiny(nn.Module):
    """waveform [B,T] 16 kHz -> log-probs [B,48]. Log-mel front end inside (64 mels, 25 ms window, 10 ms hop), per-clip normalisation."""
    def __init__(self, c=(24, 48, 80, 112)):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(16000, n_fft=400, hop_length=160, n_mels=64, f_min=40, f_max=7600)
        def dw(i, o, s):
            return nn.Sequential(nn.Conv2d(i, i, 3, s, 1, groups=i, bias=False), nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
        self.net = nn.Sequential(nn.Conv2d(1, c[0], 3, 2, 1, bias=False), nn.BatchNorm2d(c[0]), nn.ReLU(), dw(c[0], c[1], 2), dw(c[1], c[1], 1), dw(c[1], c[2], 2), dw(c[2], c[2], 1), dw(c[2], c[3], (2, 1)), dw(c[3], c[3], 1))
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(c[3] * 2, 48))
    def mel_conv(self, w):
        """ONNX-friendly log-mel input: the same STFT written as a strided conv1d with fixed cos/sin kernels."""
        n, win = 400, self.mel.spectrogram.window
        k = torch.arange(n // 2 + 1)[:, None] * torch.arange(n)[None] * (2 * torch.pi / n)
        wt = torch.cat([torch.cos(k), -torch.sin(k)], 0) * win[None]
        x = torch.nn.functional.pad(w[:, None], (n // 2, n // 2), mode="reflect")
        z = torch.nn.functional.conv1d(x, wt[:, None].to(w.dtype), stride=160)
        p = z[:, : n // 2 + 1] ** 2 + z[:, n // 2 + 1:] ** 2
        return torch.matmul(self.mel.mel_scale.fb.t(), p)
    def forward(self, w, lengths=None):
        x = torch.log((self.mel_conv(w) if getattr(self, "onnx", False) else self.mel(w)) + 1e-6)                                  # [B, 64, F]
        x = (x - x.mean((1, 2), keepdim=True)) / (x.std((1, 2), keepdim=True) + 1e-5)
        h = self.net(x[:, None])                                           # [B, C, f, t]
        h = h.mean(2)                                                      # [B, C, t]
        if lengths is not None:
            t = h.shape[-1]; tl = (lengths // 160 // 4).clamp(min=1, max=t)
            m = (torch.arange(t, device=w.device)[None] < tl[:, None]).float()[:, None]
            mean = (h * m).sum(-1) / m.sum(-1); mx = (h - 1e4 * (1 - m)).max(-1).values
        else:
            mean, mx = h.mean(-1), h.max(-1).values
        return F.log_softmax(self.fc(torch.cat([mean, mx], -1)), -1)


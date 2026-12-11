"""Shared pieces for the tiny speaker: mel front end, small Vocos-style vocoder (ConvNeXt + iSTFT head),
discriminators, losses. Everything the ONNX export needs is plain torch ops (no torch.istft)."""
import math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F

SR, HOP, NMEL = 22050, 256, 80
NF = 512            # vocoder iSTFT size
HS = 128            # vocoder iSTFT hop (2 sub-frames per mel frame)


def mel_fb():
    import librosa
    return torch.tensor(librosa.filters.mel(sr=SR, n_fft=1024, n_mels=NMEL, fmin=0, fmax=11025), dtype=torch.float32)


class MelFE(nn.Module):
    def __init__(s):
        super().__init__()
        s.register_buffer("fb", mel_fb()); s.register_buffer("win", torch.hann_window(1024))

    def forward(s, y):  # (B,L), L multiple of 256 -> (B,80,1+L/256), natural log
        S = torch.stft(y, 1024, HOP, 1024, s.win, center=True, pad_mode="reflect", return_complex=True)
        mag = (S.real ** 2 + S.imag ** 2 + 1e-9).sqrt()
        return torch.log(torch.clamp(s.fb @ mag, min=1e-5))


def pad256(y):
    n = (-len(y)) % HOP
    return np.pad(y, (0, n)) if n else y


# ---------------------------------------------------------------- vocoder
class Block(nn.Module):
    def __init__(s, D, I, k=7):
        super().__init__()
        s.dw = nn.Conv1d(D, D, k, padding=k // 2, groups=D); s.norm = nn.LayerNorm(D, eps=1e-6)
        s.p1 = nn.Linear(D, I); s.p2 = nn.Linear(I, D); s.gamma = nn.Parameter(1e-2 * torch.ones(D))

    def forward(s, x):
        r = x
        x = s.norm(s.dw(x).transpose(1, 2))
        x = s.p2(F.gelu(s.p1(x))) * s.gamma
        return r + x.transpose(1, 2)


class ISTFT(nn.Module):
    """irfft by a fixed matrix + overlap-add by 4 shifted adds (exports cleanly to ONNX)."""
    def __init__(s):
        super().__init__()
        n = torch.arange(NF).float(); k = torch.arange(NF // 2 + 1).float()
        ang = 2 * math.pi * k[:, None] * n[None, :] / NF
        w = torch.full((NF // 2 + 1,), 2.0); w[0] = 1; w[-1] = 1
        win = torch.hann_window(NF, periodic=True)
        cos = (w[:, None] * torch.cos(ang) / NF) * win[None]
        sin = (-w[:, None] * torch.sin(ang) / NF) * win[None]
        s.register_buffer("basis", torch.cat([cos, sin], 0))   # (514,512)
        s.register_buffer("win2", win ** 2)

    def ola(s, fr):  # (B,T,512) -> (B,(T-1)*128)
        B, T, _ = fr.shape
        c = fr.reshape(B, T, 4, HS)
        out = 0
        for k in range(4):
            out = out + F.pad(c[:, :, k, :], (0, 0, k, 3 - k))
        out = out.reshape(B, (T + 3) * HS)
        return out[:, 2 * HS:(T + 1) * HS]

    def forward(s, re, im):  # (B,T,257) each
        fr = torch.cat([re, im], -1) @ s.basis
        y = s.ola(fr)
        env = s.ola(s.win2.expand(fr.shape[0], fr.shape[1], NF) * 1.0)
        return y / torch.clamp(env, min=1e-3)


class Vocoder(nn.Module):
    def __init__(s, D=160, I=448, L=8):
        super().__init__()
        s.embed = nn.Conv1d(NMEL, D, 7, padding=3); s.norm = nn.LayerNorm(D, eps=1e-6)
        s.blocks = nn.ModuleList([Block(D, I) for _ in range(L)])
        s.fnorm = nn.LayerNorm(D, eps=1e-6); s.head = nn.Linear(D, 2 * 2 * (NF // 2 + 1))
        s.istft = ISTFT()

    def forward(s, mel):  # (B,80,F) -> (B,(2F-1)*128) = 256F-128 samples
        x = s.embed(mel); x = s.norm(x.transpose(1, 2)).transpose(1, 2)
        for b in s.blocks:
            x = b(x)
        x = s.head(s.fnorm(x.transpose(1, 2)))                 # (B,F,2*514)
        B, T, _ = x.shape
        x = x.reshape(B, T * 2, 2 * (NF // 2 + 1))
        h = NF // 2 + 1
        mag = torch.exp(torch.clamp(x[..., :h], max=6.0)); ph = x[..., h:]
        return s.istft(mag * torch.cos(ph), mag * torch.sin(ph))


def fit(y, n):
    return F.pad(y, (0, n - y.shape[-1])) if y.shape[-1] < n else y[..., :n]


# ---------------------------------------------------------------- discriminator + losses
class DiscR(nn.Module):
    def __init__(s, n_fft, ch=16):
        super().__init__()
        s.n, s.hop = n_fft, n_fft // 4
        s.register_buffer("win", torch.hann_window(n_fft))
        s.convs = nn.ModuleList([nn.Conv2d(1, ch, (3, 9), padding=(1, 4)),
                                 nn.Conv2d(ch, ch, (3, 9), stride=(1, 2), padding=(1, 4)),
                                 nn.Conv2d(ch, ch, (3, 9), stride=(1, 2), padding=(1, 4)),
                                 nn.Conv2d(ch, ch, (3, 9), stride=(1, 2), padding=(1, 4))])
        s.out = nn.Conv2d(ch, 1, (3, 3), padding=1)

    def forward(s, y):
        S = torch.stft(y, s.n, s.hop, s.n, s.win, return_complex=True)
        x = torch.log((S.real ** 2 + S.imag ** 2 + 1e-8).sqrt() + 1e-5).unsqueeze(1)
        fm = []
        for c in s.convs:
            x = F.leaky_relu(c(x), 0.1); fm.append(x)
        return s.out(x), fm


class MRD(nn.Module):
    def __init__(s):
        super().__init__(); s.ds = nn.ModuleList([DiscR(n) for n in (512, 1024, 2048)])

    def forward(s, y):
        return [d(y) for d in s.ds]


def mr_stft(a, b, sizes=(256, 512, 1024, 2048)):
    """multi-resolution STFT loss: spectral convergence + log-magnitude L1."""
    tot = 0
    for n in sizes:
        w = torch.hann_window(n, device=a.device)
        A = torch.stft(a, n, n // 4, n, w, return_complex=True).abs()
        B = torch.stft(b, n, n // 4, n, w, return_complex=True).abs()
        tot = tot + (A - B).norm() / (B.norm() + 1e-7) + (torch.log(A + 1e-5) - torch.log(B + 1e-5)).abs().mean()
    return tot / len(sizes)


def count(m):
    return sum(p.numel() for p in m.parameters())

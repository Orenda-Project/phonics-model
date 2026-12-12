"""Round 5 vocoder zoo. Every model: forward(mel (B,M,F), f0 (B,2,F)) -> wave (B, 256*F-128 or similar; callers use fit()).
Plain torch ops only (ONNX friendly). f0 channel 0 = (ln f0 - ln 150)/0.5 (0 if unvoiced), channel 1 = voiced flag (same as round 4).
 vocos  : round 4 design (ConvNeXt blocks + inverse-STFT head + 48 sine oscillators below 4 kHz in voiced frames), size set by D,I,L
 hifi   : HiFi-GAN V3 generator (8,8,4 transposed convs, ResBlock2 x3), f0 as two extra input channels (1.46 M)
 istft  : iSTFTNet C8C8I style (8,8 transposed convs then an inverse STFT n=16 hop=4)
 mb     : multi-band HiFi-GAN (4 PQMF bands, 8,8 transposed convs) = the streaming-friendly variant
Discriminators: MPD + MSD (HiFi-GAN, half width) + multi-resolution spectrogram discriminator."""
import sys, os, math, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.expanduser("~/kamal/phonics-model/round2/speaker_tiny"))
from common import ISTFT, Block, NF, HS, SR, HOP, mr_stft, fit, count, DiscR, pad256
from vocf0 import f0_track, F0REF, F0SC, NH
from torch.nn.utils import weight_norm


class Mel(nn.Module):
    def __init__(s, nmel=80, nfft=1024, hop=HOP, fmax=11025):
        super().__init__()
        import librosa
        s.nfft, s.hop = nfft, hop
        s.register_buffer("fb", torch.tensor(librosa.filters.mel(sr=SR, n_fft=nfft, n_mels=nmel, fmin=0, fmax=fmax), dtype=torch.float32))
        s.register_buffer("win", torch.hann_window(nfft))

    def forward(s, y):
        S = torch.stft(y, s.nfft, s.hop, s.nfft, s.win, center=True, pad_mode="reflect", return_complex=True)
        return torch.log(torch.clamp(s.fb @ (S.real ** 2 + S.imag ** 2 + 1e-9).sqrt(), min=1e-5))


# ---------------------------------------------------------------- vocos (round 4 design, scalable)
class VocosF0(nn.Module):
    def __init__(s, nmel=80, D=160, I=448, L=8, harm=True):
        super().__init__()
        s.embed = nn.Conv1d(nmel + 2, D, 7, padding=3); s.norm = nn.LayerNorm(D, eps=1e-6)
        s.blocks = nn.ModuleList([Block(D, I) for _ in range(L)])
        s.fnorm = nn.LayerNorm(D, eps=1e-6); s.head = nn.Linear(D, 2 * 2 * (NF // 2 + 1)); s.istft = ISTFT(); s.harm = harm
        if harm:
            s.hh = nn.Linear(D, NH); nn.init.zeros_(s.hh.weight); nn.init.constant_(s.hh.bias, -2.0)
            s.register_buffer("hidx", torch.arange(1, NH + 1).float().view(1, NH, 1))
            lm = torch.zeros(1, 1, NF // 2 + 1); lm[..., :93] = 1.0; s.register_buffer("lowmask", lm)

    def forward(s, mel, f0):
        x = s.embed(torch.cat([mel, f0], 1)); x = s.norm(x.transpose(1, 2)).transpose(1, 2)
        for b in s.blocks: x = b(x)
        x = s.fnorm(x.transpose(1, 2)); h = s.head(x); B, T, _ = h.shape
        h = h.reshape(B, T * 2, 2 * (NF // 2 + 1)); hh = NF // 2 + 1
        mag = torch.exp(torch.clamp(h[..., :hh], max=6.0)); ph = h[..., hh:]
        if s.harm:
            vsub = f0[:, 1].unsqueeze(2).expand(B, T, 2).reshape(B, T * 2, 1); mag = mag * (1 - vsub * s.lowmask)
        y = s.istft(mag * torch.cos(ph), mag * torch.sin(ph))
        if not s.harm: return y
        lf0, v = f0[:, 0], f0[:, 1]; f0hz = 150.0 * torch.exp(F0SC * lf0); n = (T - 1) * HOP + 1
        up = lambda z: F.interpolate(z.unsqueeze(1), size=n, mode="linear", align_corners=True)
        f0s, vs = up(f0hz), up(v); cyc = torch.cumsum((f0s / SR).double(), -1); phase = 2 * math.pi * (cyc - torch.floor(cyc)).float()
        amp = F.softplus(s.hh(x)).transpose(1, 2) * 0.05; amps = F.interpolate(amp, size=n, mode="linear", align_corners=True)
        ok = (s.hidx * f0s < 10000.0).float(); hm = (amps * ok * torch.sin(s.hidx * phase)).sum(1) * vs[:, 0]
        return y + F.pad(hm, (0, y.shape[-1] - n))


# ---------------------------------------------------------------- HiFi-GAN family
def _pad(k, d=1): return (k * d - d) // 2


class ResBlock2(nn.Module):
    def __init__(s, ch, k, dil):
        super().__init__(); s.c = nn.ModuleList([weight_norm(nn.Conv1d(ch, ch, k, 1, dilation=d, padding=_pad(k, d))) for d in dil])

    def forward(s, x):
        for c in s.c: x = x + c(F.leaky_relu(x, 0.1))
        return x


class HiFiBody(nn.Module):
    """conv_pre -> [leaky, transposed conv, mean of 3 resblocks]* -> returns features at the final rate"""
    def __init__(s, cin, ups, ks, ch0, kernels=(3, 5, 7), dils=((1, 2), (2, 6), (3, 12))):
        super().__init__()
        s.pre = weight_norm(nn.Conv1d(cin, ch0, 7, 1, padding=3)); s.ups = nn.ModuleList(); s.res = nn.ModuleList(); c = ch0
        for u, k in zip(ups, ks):
            s.ups.append(weight_norm(nn.ConvTranspose1d(c, c // 2, k, u, padding=(k - u) // 2))); c //= 2
            s.res.append(nn.ModuleList([ResBlock2(c, kk, dd) for kk, dd in zip(kernels, dils)]))
        s.cout = c

    def forward(s, x):
        x = s.pre(x)
        for u, rs in zip(s.ups, s.res):
            x = u(F.leaky_relu(x, 0.1)); x = sum(r(x) for r in rs) / len(rs)
        return F.leaky_relu(x, 0.01)


class HiFiV3(nn.Module):
    def __init__(s, nmel=80, ch0=256):
        super().__init__(); s.body = HiFiBody(nmel + 2, (8, 8, 4), (16, 16, 8), ch0); s.post = weight_norm(nn.Conv1d(s.body.cout, 1, 7, 1, padding=3))

    def forward(s, mel, f0):
        y = torch.tanh(s.post(s.body(torch.cat([mel, f0], 1))))[:, 0]
        return y[:, 128:]        # frame i must sit at sample 256*i


class ISTFTg(nn.Module):
    def __init__(s, n, hop):
        super().__init__(); s.n, s.hop = n, hop; k = torch.arange(n // 2 + 1).float(); t = torch.arange(n).float()
        ang = 2 * math.pi * k[:, None] * t[None, :] / n; w = torch.full((n // 2 + 1,), 2.0); w[0] = 1; w[-1] = 1; win = torch.hann_window(n, periodic=True)
        s.register_buffer("basis", torch.cat([(w[:, None] * torch.cos(ang) / n) * win[None], (-w[:, None] * torch.sin(ang) / n) * win[None]], 0)); s.register_buffer("win2", win ** 2)

    def ola(s, fr):
        B, T, n = fr.shape; r = n // s.hop; c = fr.reshape(B, T, r, s.hop); out = 0
        for k in range(r): out = out + F.pad(c[:, :, k, :], (0, 0, k, r - 1 - k))
        return out.reshape(B, (T + r - 1) * s.hop)

    def forward(s, re, im):
        fr = torch.cat([re, im], -1) @ s.basis; y = s.ola(fr); env = s.ola(s.win2.expand(fr.shape[0], fr.shape[1], s.n) * 1.0)
        r = s.n // s.hop; return (y / torch.clamp(env, min=1e-3))[:, (s.n // 2):]


class ISTFTNet(nn.Module):
    def __init__(s, nmel=80, ch0=256, n=16, hop=4):
        super().__init__(); s.body = HiFiBody(nmel + 2, (8, 8), (16, 16), ch0); h = n // 2 + 1
        s.post = weight_norm(nn.Conv1d(s.body.cout, 2 * h, 7, 1, padding=3)); s.h = h; s.istft = ISTFTg(n, hop)

    def forward(s, mel, f0):
        x = s.post(s.body(torch.cat([mel, f0], 1))).transpose(1, 2)          # (B,T,2h), T = 64F
        mag = torch.exp(torch.clamp(x[..., :s.h], max=6.0)); ph = torch.sin(x[..., s.h:]) * math.pi
        y = s.istft(mag * torch.cos(ph), mag * torch.sin(ph)); return y[:, 128:]


class PQMF(nn.Module):
    def __init__(s, N=4, taps=62, cutoff=0.15, beta=9.0):
        super().__init__()
        n = np.arange(taps + 1)
        import scipy.signal as ss
        wproto = ss.windows.kaiser(taps + 1, beta); proto = 2 * cutoff * np.sinc(2 * cutoff * (n - taps / 2)) * wproto
        g = np.zeros((N, taps + 1))
        for k in range(N): g[k] = 2 * proto * np.cos((2 * k + 1) * np.pi / (2 * N) * (n - taps / 2) - (-1) ** k * np.pi / 4)
        s.N, s.taps = N, taps; s.register_buffer("syn", torch.tensor(g, dtype=torch.float32).unsqueeze(1) * N)   # (N,1,taps+1) used as ConvTranspose weights (in=N,out=1)

    def synthesis(s, x):   # (B,N,T) -> (B, T*N)
        w = s.syn                          # (N,1,taps+1): in_channels=N, out=1
        y = F.conv_transpose1d(x, w, stride=s.N, padding=s.taps // 2)
        return y[:, 0]

    def analysis(s, y):    # for losses on sub-bands (not used)
        raise NotImplementedError


class MBHiFi(nn.Module):
    def __init__(s, nmel=80, ch0=256, bands=4):
        super().__init__(); s.bands = bands; s.body = HiFiBody(nmel + 2, (8, 8), (16, 16), ch0); s.post = weight_norm(nn.Conv1d(s.body.cout, bands, 7, 1, padding=3)); s.pq = PQMF(bands)

    def forward(s, mel, f0):
        x = torch.tanh(s.post(s.body(torch.cat([mel, f0], 1)))); y = s.pq.synthesis(x); return y[:, 128:]


def build(arch, nmel=80, **kw):
    if arch == "vocos": return VocosF0(nmel, **kw)
    if arch == "hifi": return HiFiV3(nmel, **kw)
    if arch == "istft": return ISTFTNet(nmel, **kw)
    if arch == "mb": return MBHiFi(nmel, **kw)
    raise ValueError(arch)


# ---------------------------------------------------------------- discriminators
class DP(nn.Module):
    def __init__(s, p, w=0.5):
        super().__init__(); s.p = p; c = [int(x * w) for x in (32, 128, 512, 1024)]
        ch = [1] + c; s.convs = nn.ModuleList([weight_norm(nn.Conv2d(ch[i], ch[i + 1], (5, 1), (3, 1), (2, 0))) for i in range(4)] + [weight_norm(nn.Conv2d(c[-1], c[-1], (5, 1), 1, (2, 0)))])
        s.out = weight_norm(nn.Conv2d(c[-1], 1, (3, 1), 1, (1, 0)))

    def forward(s, y):
        B, T = y.shape
        if T % s.p: y = F.pad(y, (0, s.p - T % s.p), "reflect")
        x = y.reshape(B, 1, -1, s.p); fm = []
        for c in s.convs: x = F.leaky_relu(c(x), 0.1); fm.append(x)
        return s.out(x), fm


class DS(nn.Module):
    def __init__(s, w=0.5):
        super().__init__(); c = [int(x * w) for x in (128, 128, 256, 512, 1024, 1024, 1024)]
        s.convs = nn.ModuleList([weight_norm(nn.Conv1d(1, c[0], 15, 1, 7)), weight_norm(nn.Conv1d(c[0], c[1], 41, 2, 20, groups=4)), weight_norm(nn.Conv1d(c[1], c[2], 41, 2, 20, groups=16)),
                                 weight_norm(nn.Conv1d(c[2], c[3], 41, 4, 20, groups=16)), weight_norm(nn.Conv1d(c[3], c[4], 41, 4, 20, groups=16)), weight_norm(nn.Conv1d(c[4], c[5], 41, 1, 20, groups=16)), weight_norm(nn.Conv1d(c[5], c[6], 5, 1, 2))])
        s.out = weight_norm(nn.Conv1d(c[6], 1, 3, 1, 1))

    def forward(s, y):
        x = y.unsqueeze(1); fm = []
        for c in s.convs: x = F.leaky_relu(c(x), 0.1); fm.append(x)
        return s.out(x), fm


class Discs(nn.Module):
    def __init__(s, w=0.5, msd_w=0.25, nscale=2, mrd_ch=16):
        super().__init__()
        s.mpd = nn.ModuleList([DP(p, w) for p in (2, 3, 5, 7, 11)]); s.msd = nn.ModuleList([DS(msd_w) for _ in range(nscale)])
        s.mrd = nn.ModuleList([DiscR(n, mrd_ch) for n in (512, 1024, 2048)])

    def forward(s, y):
        out = [d(y) for d in s.mpd]
        ys = y
        for i, d in enumerate(s.msd):
            if i: ys = F.avg_pool1d(ys.unsqueeze(1), 4, 2, 2)[:, 0]
            out.append(d(ys))
        out += [d(y) for d in s.mrd]
        return out

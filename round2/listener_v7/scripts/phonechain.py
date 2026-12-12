"""phone-mic degradation (torch, any device); identical to the chain used on the STUDENT input in train_tiny7.py.
   degrade(x[B,T], lo[B], hi[B], g) -> [B,T] unit-std;  lo/hi = content sample range inside the window."""
import numpy as np, torch
def degrade(x, lo, hi, g):
    B, T = x.shape; dv = x.device; out = x.clone(); ar = torch.arange(T, device=dv)[None]
    inside = ((ar >= lo[:, None]) & (ar < hi[:, None])).float(); n_in = inside.sum(1).clamp(min=1)
    def rms(v): return ((v ** 2 * inside).sum(1) / n_in).sqrt().clamp(min=1e-6)
    def U(a, b, n=B): return torch.rand(n, device=dv, generator=g) * (b - a) + a
    def P(p): return (torch.rand(B, device=dv, generator=g) < p)
    # 1 reverb (room): exponential-decay noise IR, FFT convolution
    m = P(0.25)
    if m.any():
        L = 4000; t = torch.arange(L, device=dv)[None] / 16000; rt = U(0.1, 0.6)[:, None]
        ir = torch.randn(B, L, device=dv, generator=g) * torch.exp(-6.9 * t / rt); ir[:, 0] = 1.0; ir = ir / ir.abs().sum(1, keepdim=True) * 4 * U(0.3, 1.0)[:, None]
        wet = torch.fft.irfft(torch.fft.rfft(out, T + L) * torch.fft.rfft(ir, T + L), T + L)[:, :T]; d = U(0.2, 0.8)[:, None]
        out = torch.where(m[:, None], out * (1 - d) + wet * d, out)
    # 2 band limit / phone mic roll-off (FFT mask with soft edges)
    m = P(0.7)
    F_ = torch.fft.rfft(out); fr = torch.fft.rfftfreq(T, 1 / 16000).to(dv)[None]
    lowc = U(40, 450)[:, None]; hic = torch.where(P(0.4), U(3200, 4200), U(5500, 7900))[:, None]
    mask = torch.sigmoid((fr - lowc) / (lowc * 0.15 + 5)) * torch.sigmoid((hic - fr) / (hic * 0.06 + 5))
    out = torch.where(m[:, None], torch.fft.irfft(F_ * mask, T), out)
    # 3 AGC / soft compression
    m = P(0.5); gg = U(1.0, 6.0)[:, None]; pk = out.abs().amax(1, keepdim=True).clamp(min=1e-6)
    out = torch.where(m[:, None], torch.tanh(gg * out / pk) / torch.tanh(gg) * pk, out)
    # 4 codec-like: mu-law quantisation (6-8 bit) on a subset
    m = P(0.3); q = (2 ** torch.randint(5, 8, (B,), device=dv, generator=g).float())[:, None]; pk = out.abs().amax(1, keepdim=True).clamp(min=1e-6); y = out / pk
    ml = torch.sign(y) * torch.log1p(255 * y.abs()) / np.log(256.0); ml = torch.round(ml * q) / q; y2 = torch.sign(ml) * (torch.exp(ml.abs() * np.log(256.0)) - 1) / 255
    out = torch.where(m[:, None], y2 * pk, out)
    # 5 noise: coloured, SNR 3-30 dB over the content; 1/3 get slow amplitude modulation (babble / traffic-like)
    m = P(0.75); w_ = torch.randn(B, T, device=dv, generator=g); Fw = torch.fft.rfft(w_); beta = U(0.0, 1.6)[:, None]
    nz = torch.fft.irfft(Fw / (torch.arange(Fw.shape[1], device=dv)[None] + 1.0) ** (beta / 2), T); nz = nz / nz.std(1, keepdim=True).clamp(min=1e-6)
    mod = P(0.33)[:, None].float(); am = 0.5 + 0.5 * torch.sin(2 * np.pi * U(0.5, 6)[:, None] * ar / 16000 + U(0, 6.28)[:, None]); nz = nz * (1 - mod + mod * (0.3 + am))
    snr = U(3, 30)[:, None]; out = torch.where(m[:, None], out + nz * rms(out)[:, None] * 10 ** (-snr / 20), out)
    # 6 rumble / handling thump (low-frequency burst)
    m = P(0.15); th = torch.sin(2 * np.pi * U(20, 80)[:, None] * ar / 16000) * torch.exp(-((ar - U(0, T)[:, None]) / 1500.0) ** 2) * rms(out)[:, None] * U(0.5, 3)[:, None]
    out = torch.where(m[:, None], out + th, out)
    # 7 random clipping
    m = P(0.1); out = torch.where(m[:, None], torch.clamp(out * U(2, 8)[:, None] / out.abs().amax(1, keepdim=True).clamp(min=1e-6), -1, 1), out)
    out = torch.nan_to_num(out); return out / (out.std(1, keepdim=True).clamp(min=1e-6))

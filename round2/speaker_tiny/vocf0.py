"""Vocoder with explicit pitch input: mel (80) + normalised log-F0 + voiced flag (2 channels). Fixes the missing-harmonics problem
(a smooth 80-bin mel cannot carry the pitch of low voices, so a mel-only vocoder makes breathy / noisy vowels)."""
import numpy as np, torch, torch.nn as nn
from common import *
F0REF = math.log(150.0); F0SC = 0.5


def f0_track(y, F):
    """(2,F) tensor: [ (ln f0 - ln150)/0.5 (0 where unvoiced), voiced flag ] on the mel frame grid (frame i centred at i*256)."""
    import parselmouth
    out = np.zeros((2, F), np.float32)
    try:
        snd = parselmouth.Sound(np.asarray(y, dtype=np.float64), sampling_frequency=SR)
        pit = snd.to_pitch_ac(time_step=HOP / SR, pitch_floor=60, pitch_ceiling=600)
        t = np.arange(F) * HOP / SR
        f0 = np.array([pit.get_value_at_time(x) for x in t], dtype=np.float64)
        v = np.isfinite(f0) & (f0 > 0)
        out[0, v] = (np.log(f0[v]) - F0REF) / F0SC; out[1, v] = 1
    except Exception:
        pass
    return torch.tensor(out)


NH = 48  # harmonics in the explicit harmonic oscillator bank


class VocoderF0(Vocoder):
    """mel + pitch -> wave. With harm=True a bank of NH sine oscillators (phase = running sum of the F0 track) is added to the
    iSTFT output, so voiced sounds are periodic by construction (a smooth mel cannot carry the pitch). Deterministic, no noise input."""
    def __init__(s, harm=False, **kw):
        super().__init__(**kw)
        old = s.embed; s.embed = nn.Conv1d(NMEL + 2, old.out_channels, 7, padding=3)
        s.harm = harm
        if harm:
            s.hh = nn.Linear(old.out_channels, NH); nn.init.zeros_(s.hh.weight); nn.init.constant_(s.hh.bias, -2.0)
            s.register_buffer("hidx", torch.arange(1, NH + 1).float().view(1, NH, 1))
            lm = torch.zeros(1, 1, NF // 2 + 1); lm[..., :93] = 1.0      # bins below ~4 kHz
            s.register_buffer("lowmask", lm)

    def forward(s, mel, f0):  # mel (B,80,F), f0 (B,2,F)
        x = s.embed(torch.cat([mel, f0], 1)); x = s.norm(x.transpose(1, 2)).transpose(1, 2)
        for b in s.blocks: x = b(x)
        x = s.fnorm(x.transpose(1, 2))                      # (B,F,D)
        h = s.head(x); B, T, _ = h.shape
        h = h.reshape(B, T * 2, 2 * (NF // 2 + 1)); hh = NF // 2 + 1
        mag = torch.exp(torch.clamp(h[..., :hh], max=6.0)); ph = h[..., hh:]
        if s.harm:   # in voiced frames the oscillator bank must carry everything below 4 kHz: the iSTFT branch is switched off there
            vsub = f0[:, 1].unsqueeze(2).expand(B, T, 2).reshape(B, T * 2, 1)
            mag = mag * (1 - vsub * s.lowmask)
        y = s.istft(mag * torch.cos(ph), mag * torch.sin(ph))     # (B,256F-128)
        if not s.harm: return y
        lf0, v = f0[:, 0], f0[:, 1]                          # (B,F)
        f0hz = 150.0 * torch.exp(F0SC * lf0)                 # unvoiced frames: lf0=0 -> 150 Hz, gated by v
        n = (T - 1) * HOP + 1
        up = lambda z: torch.nn.functional.interpolate(z.unsqueeze(1), size=n, mode="linear", align_corners=True)   # (B,1,n)
        f0s, vs = up(f0hz), up(v)
        cyc = torch.cumsum((f0s / SR).double(), -1)           # running phase in cycles, float64 so torch and ONNX agree
        phase = 2 * math.pi * (cyc - torch.floor(cyc)).float()   # (B,1,n)
        amp = torch.nn.functional.softplus(s.hh(x)).transpose(1, 2) * 0.05            # (B,NH,F)
        amps = torch.nn.functional.interpolate(amp, size=n, mode="linear", align_corners=True)
        ok = (s.hidx * f0s < 10000.0).float()
        harm = (amps * ok * torch.sin(s.hidx * phase)).sum(1) * vs[:, 0]                # (B,n)
        harm = torch.nn.functional.pad(harm, (0, y.shape[-1] - n))
        return y + harm

    def load_mel_only(s, sd):
        """init from a mel-only vocoder checkpoint; the two new input channels start at zero weight."""
        w = sd["embed.weight"]; sd = dict(sd); sd["embed.weight"] = torch.cat([w, torch.zeros(w.shape[0], 2, w.shape[2])], 1)
        s.load_state_dict(sd, strict=False)

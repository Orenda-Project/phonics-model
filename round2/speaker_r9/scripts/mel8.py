"""Native BigVGAN-base mel (fmax 8000, n_fft 1024, hop 256, win 1024, reflect pad 384, no centre, natural log clamp 1e-5), as used by nvidia/bigvgan_base_22khz_80band.
MelFE8 returns 1+L/256 frames (last frame repeated) so it lines up with the project's F0 track and acoustic model grid. Also MelFE11 = the project mel (fmax 11025) = common.MelFE."""
import torch, torch.nn as nn, torch.nn.functional as F, librosa
from common import MelFE, SR, HOP
class MelFE8(nn.Module):
    def __init__(s):
        super().__init__(); s.register_buffer("fb", torch.tensor(librosa.filters.mel(sr=SR, n_fft=1024, n_mels=80, fmin=0, fmax=8000), dtype=torch.float32)); s.register_buffer("win", torch.hann_window(1024))
    def forward(s, y):  # (B,L) L multiple of 256
        y = F.pad(y[:, None], (384, 384), mode="reflect")[:, 0]
        S = torch.stft(y, 1024, HOP, 1024, s.win, center=False, return_complex=True); mag = (S.real ** 2 + S.imag ** 2 + 1e-9).sqrt()
        m = torch.log(torch.clamp(s.fb @ mag, min=1e-5)); return torch.cat([m, m[:, :, -1:]], 2)

"""Tiny acoustic model: (sound id sequence, frames per sound, voice id, method id) -> log-mel (B,80,F).
No sampling noise: synthesis is deterministic. Progress features give onset / hold / release explicitly."""
import math, torch, torch.nn as nn, torch.nn.functional as F
from common import NMEL

NEDGE = 8  # frames counted from the start / end of each sound as learned "edge position" embeddings


class ABlock(nn.Module):
    def __init__(s, D, I, dil, k=5):
        super().__init__()
        s.dw = nn.Conv1d(D, D, k, padding=dil * (k // 2), dilation=dil, groups=D)
        s.norm = nn.LayerNorm(D, eps=1e-6); s.film = nn.Linear(D, 2 * D)
        s.p1 = nn.Linear(D, I); s.p2 = nn.Linear(I, D)

    def forward(s, x, g):  # x (B,T,D), g (B,D)
        h = s.dw(x.transpose(1, 2)).transpose(1, 2)
        sc, sh = s.film(g).unsqueeze(1).chunk(2, -1)
        h = s.norm(h) * (1 + sc) + sh
        return x + s.p2(F.gelu(s.p1(h)))


class Acoustic(nn.Module):
    def __init__(s, nsound=47, nvoice=20, nmeth=8, D=128, I=256, dils=(1, 2, 4, 1, 2, 4), f0=False, glide=False):
        super().__init__()
        s.snd = nn.Embedding(nsound + 1, D); s.voice = nn.Embedding(nvoice, D); s.meth = nn.Embedding(nmeth, D)
        nn.init.normal_(s.meth.weight, std=0.02)
        s.e0 = nn.Embedding(NEDGE, D); s.e1 = nn.Embedding(NEDGE, D)
        s.pos = nn.Linear(14 + (4 if glide else 0), D)
        s.blocks = nn.ModuleList([ABlock(D, I, d) for d in dils])
        s.norm = nn.LayerNorm(D, eps=1e-6); s.out = nn.Linear(D, NMEL + (2 if f0 else 0))
        s.nsound = nsound; s.glide = glide
        if glide: s.snd1 = nn.Embedding(nsound + 1, D); nn.init.zeros_(s.snd1.weight)   # end-of-sound target; start target is s.snd

    def frame_feats(s, sid, nfr):
        """sid (B,T) int64, nfr (B,T) int64 (0 = padded token). Returns token index per frame, in-token index, token length, valid."""
        B, T = nfr.shape
        cs = torch.cumsum(nfr, 1)                                  # (B,T)
        Fm = cs[:, -1].max()
        f = torch.arange(Fm, device=nfr.device)[None, :, None]       # (1,F,1)
        tok = (f >= cs[:, None, :]).sum(-1).clamp(max=T - 1)        # (B,F)
        start = cs - nfr
        i = f[..., 0] - torch.gather(start, 1, tok)
        n = torch.gather(nfr, 1, tok)
        valid = (f[..., 0] < cs[:, -1:])
        return tok, i, n, valid

    def forward(s, sid, nfr, voice, meth):
        tok, i, n, valid = s.frame_feats(sid, nfr)
        nf = n.clamp(min=1).float(); i_f = torch.minimum(i.float(), nf - 1)
        p = (i_f + 0.5) / nf
        ks = (1, 2, 3, 4, 6, 8) if s.glide else (1, 2, 3, 4)
        feats = [torch.sin(math.pi * k * p) for k in ks] + [torch.cos(math.pi * k * p) for k in ks]
        feats += [p, torch.log(nf * 0.0116) / 2, i_f / 86.0, (nf - 1 - i_f) / 86.0, torch.log1p(i_f) / 4, torch.log1p(nf - 1 - i_f) / 4]
        x = s.pos(torch.stack(feats, -1))
        sg = torch.gather(sid, 1, tok); e0 = s.snd(sg)
        if s.glide:   # two-target glide: start and end quality blended along the sound; one sound id as input
            r = torch.sigmoid(8 * (p - 0.5)).unsqueeze(-1); e0 = e0 + r * s.snd1(sg)
        x = x + e0 + s.e0(i.clamp(max=NEDGE - 1)) + s.e1((n - 1 - i).clamp(min=0, max=NEDGE - 1))
        g = s.voice(voice) + s.meth(meth)
        x = x + g.unsqueeze(1)
        for b in s.blocks:
            x = b(x, g)
        return s.out(s.norm(x)).transpose(1, 2), valid       # (B,80,F)

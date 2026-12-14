"""Round 7 student vocoders: HiFi-GAN-style generator (transposed-conv upsampler 8x8x2x2 = 256, ResBlock1 x 3 kernels), input = our 80-mel + 2 pitch channels
(ln F0 and voiced flag, same interface as round 4/5 VocoderF0, so the acoustic model plugs in unchanged). No weight norm (plain convs: clean ONNX).
Sizes (params, fp16 MB): c=176 1.6 M / 3.3 ; c=248 3.2 M / 6.4 ; c=352 6.5 M / 13 ; c=496 13 M / 26 (c=512 = HiFi-GAN V1)."""
import math, torch, torch.nn as nn, torch.nn.functional as F


def gp(k, d): return (k * d - d) // 2


class RB1(nn.Module):
    def __init__(s, ch, k, dil):
        super().__init__()
        s.c1 = nn.ModuleList([nn.Conv1d(ch, ch, k, 1, dilation=d, padding=gp(k, d)) for d in dil])
        s.c2 = nn.ModuleList([nn.Conv1d(ch, ch, k, 1, dilation=1, padding=gp(k, 1)) for _ in dil])

    def forward(s, x):
        for a, b in zip(s.c1, s.c2): x = b(F.leaky_relu(a(F.leaky_relu(x, 0.1)), 0.1)) + x
        return x


class GenS(nn.Module):
    def __init__(s, c=248, nin=82, rates=(8, 8, 2, 2), ks=(16, 16, 4, 4), rk=(3, 7, 11), rd=((1, 3, 5),) * 3):
        super().__init__()
        s.c, s.nin, s.rates = c, nin, rates
        s.pre = nn.Conv1d(nin, c, 7, 1, padding=3)
        s.ups = nn.ModuleList([nn.ConvTranspose1d(c // 2 ** i, c // 2 ** (i + 1), k, u, padding=(k - u) // 2) for i, (u, k) in enumerate(zip(rates, ks))])
        s.rbs = nn.ModuleList([RB1(c // 2 ** (i + 1), k, d) for i in range(len(rates)) for k, d in zip(rk, rd)])
        s.nk = len(rk); s.post = nn.Conv1d(c // 2 ** len(rates), 1, 7, 1, padding=3)

    def forward(s, mel, f0=None):   # mel (B,80,F) [ln], f0 (B,2,F) -> (B, 256*F)
        x = torch.cat([mel, f0], 1) if f0 is not None else mel
        x = s.pre(x)
        for i, up in enumerate(s.ups):
            x = up(F.leaky_relu(x, 0.1)); xs = 0
            for j in range(s.nk): xs = xs + s.rbs[i * s.nk + j](x)
            x = xs / s.nk
        return torch.tanh(s.post(F.leaky_relu(x)))[:, 0]


def count(m): return sum(p.numel() for p in m.parameters())


if __name__ == "__main__":
    for c in (176, 248, 352, 496, 512): g = GenS(c); print(c, count(g) / 1e6, "M params", count(g) * 2 / 1e6, "MB fp16")


def prune_state(sd, c, rates=(8, 8, 2, 2)):
    """Structured channel pruning: take a GenS(512)-shaped state dict (e.g. the pretrained HiFi-GAN V1) and keep the highest-L1-norm channels at every stage so it fits GenS(c).
    Stage s width = c // 2**s. Importance of a channel = L1 of the weights that write it + read it. Returns a state dict for GenS(c)."""
    n = len(rates); nk = 3; W = [sd["pre.weight"].shape[0] // 2 ** s for s in range(n + 1)]; Wn = [c // 2 ** s for s in range(n + 1)]; keep = []
    for s in range(n + 1):
        imp = 0
        if s == 0: imp = sd["pre.weight"].abs().sum((1, 2)) + sd["ups.0.weight"].abs().sum((1, 2))
        else:
            imp = sd[f"ups.{s-1}.weight"].abs().sum((0, 2))
            for j in range(nk): imp = imp + sd[f"rbs.{(s-1)*nk+j}.c2.0.weight"].abs().sum((1, 2)) + sd[f"rbs.{(s-1)*nk+j}.c2.1.weight"].abs().sum((1, 2)) + sd[f"rbs.{(s-1)*nk+j}.c2.2.weight"].abs().sum((1, 2))
            imp = imp + (sd[f"ups.{s}.weight"].abs().sum((1, 2)) if s < n else sd["post.weight"].abs().sum((0, 2)))
        keep.append(torch.sort(torch.topk(imp, Wn[s]).indices).values)
    o = {}
    o["pre.weight"] = sd["pre.weight"][keep[0]]; o["pre.bias"] = sd["pre.bias"][keep[0]]
    for i in range(n):
        o[f"ups.{i}.weight"] = sd[f"ups.{i}.weight"][keep[i]][:, keep[i + 1]]; o[f"ups.{i}.bias"] = sd[f"ups.{i}.bias"][keep[i + 1]]
        for j in range(nk):
            for cc in ("c1", "c2"):
                for d in range(3):
                    k = f"rbs.{i*nk+j}.{cc}.{d}"; o[k + ".weight"] = sd[k + ".weight"][keep[i + 1]][:, keep[i + 1]]; o[k + ".bias"] = sd[k + ".bias"][keep[i + 1]]
    o["post.weight"] = sd["post.weight"][:, keep[n]]; o["post.bias"] = sd["post.bias"]
    return o

"""HiFi-GAN generator (V1 layout, jik876/hifi-gan, MIT) to load the UNIVERSAL_V1 checkpoint. Weight-norm convs, leaky ReLU 0.1."""
import json, torch, torch.nn as nn, torch.nn.functional as F
from torch.nn.utils import weight_norm


def gp(k, d): return int((k * d - d) / 2)


class ResBlock1(nn.Module):
    def __init__(s, ch, k=3, dil=(1, 3, 5)):
        super().__init__()
        s.convs1 = nn.ModuleList([weight_norm(nn.Conv1d(ch, ch, k, 1, dilation=d, padding=gp(k, d))) for d in dil])
        s.convs2 = nn.ModuleList([weight_norm(nn.Conv1d(ch, ch, k, 1, dilation=1, padding=gp(k, 1))) for _ in dil])

    def forward(s, x):
        for c1, c2 in zip(s.convs1, s.convs2): x = c2(F.leaky_relu(c1(F.leaky_relu(x, 0.1)), 0.1)) + x
        return x


class Generator(nn.Module):
    def __init__(s, h):
        super().__init__()
        s.nk = len(h["resblock_kernel_sizes"]); s.nu = len(h["upsample_rates"]); c0 = h["upsample_initial_channel"]
        s.conv_pre = weight_norm(nn.Conv1d(h["num_mels"], c0, 7, 1, padding=3))
        s.ups = nn.ModuleList([weight_norm(nn.ConvTranspose1d(c0 // 2 ** i, c0 // 2 ** (i + 1), k, u, padding=(k - u) // 2))
                               for i, (u, k) in enumerate(zip(h["upsample_rates"], h["upsample_kernel_sizes"]))])
        s.resblocks = nn.ModuleList()
        for i in range(len(s.ups)):
            ch = c0 // 2 ** (i + 1)
            for k, d in zip(h["resblock_kernel_sizes"], h["resblock_dilation_sizes"]): s.resblocks.append(ResBlock1(ch, k, d))
        s.conv_post = weight_norm(nn.Conv1d(ch, 1, 7, 1, padding=3))

    def forward(s, x):
        x = s.conv_pre(x)
        for i in range(s.nu):
            x = s.ups[i](F.leaky_relu(x, 0.1)); xs = None
            for j in range(s.nk):
                r = s.resblocks[i * s.nk + j](x); xs = r if xs is None else xs + r
            x = xs / s.nk
        return torch.tanh(s.conv_post(F.leaky_relu(x)))


def load_hifigan(d, dev):
    h = json.load(open(f"{d}/config.json")); G = Generator(h).to(dev)
    sd = torch.load(f"{d}/g_02500000", map_location=dev, weights_only=False)
    G.load_state_dict(sd["generator"])
    for m in G.modules():
        if hasattr(m, "weight_g"): torch.nn.utils.remove_weight_norm(m)
    G.eval(); return G, h

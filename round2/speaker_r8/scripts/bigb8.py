import os, sys, json, torch
D2 = os.path.expanduser("~/kamal/phonics-model/round2"); P = f"{D2}/speaker_r7/pretrained"
sys.path.insert(0, f"{P}/pylib_bigvgan")
import bigvgan as _bv
from bigvgan.env import AttrDict as _AD
class BigB(torch.nn.Module):
    """BigVGAN base (14 M, snakebeta, MIT) with a new 82-channel input (our 80-mel + 2 pitch channels); conv_pre initialised from the pretrained 80-band layer, pitch channels from zero."""
    def __init__(s):
        super().__init__(); d = f"{P}/hf_nvidia__bigvgan_base_22khz_80band"; h = _AD(json.load(open(f"{d}/config.json"))); h.num_mels = 82
        s.net = _bv.BigVGAN(h, use_cuda_kernel=False); sd = torch.load(f"{d}/bigvgan_generator.pt", map_location="cpu", weights_only=False)["generator"]
        for k in list(sd):
            if k.startswith("conv_pre.weight_v") or k.startswith("conv_pre.weight_g"): pass
        # weight norm: rebuild conv_pre weight from g,v, pad, then reassign
        wv, wg = sd.pop("conv_pre.weight_v"), sd.pop("conv_pre.weight_g"); w = wv * (wg / wv.flatten(1).norm(dim=1).view(-1, 1, 1)); w = torch.cat([w, torch.zeros(w.shape[0], 2, w.shape[2])], 1)
        miss = s.net.load_state_dict(sd, strict=False); assert all(k.startswith("conv_pre") for k in miss.missing_keys), miss
        torch.nn.utils.remove_weight_norm(s.net.conv_pre); s.net.conv_pre.weight.data.copy_(w); s.net.conv_pre.bias.data.copy_(sd["conv_pre.bias"]); s.c = "bigbase"
    def forward(s, mel, f0=None): return s.net(torch.cat([mel, f0], 1))[:, 0]

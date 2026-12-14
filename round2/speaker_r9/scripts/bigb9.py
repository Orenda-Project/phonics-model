"""BigVGAN base (14 M, snakebeta, MIT) with 82 input channels (80 mel + 2 pitch channels). basis 'mel11' = project mel (fmax 11025, adapted by fine-tuning, like r8); 'mel8' = the pretrained model's own mel (fmax 8000): at init the pitch channels are zero so the output equals the untouched pretrained model."""
import os, sys, json, torch
D2 = os.path.expanduser("~/kamal/phonics-model/round2"); P = os.environ.get("PRETRAINED", f"{D2}/speaker_r7/pretrained"); sys.path.insert(0, f"{P}/pylib_bigvgan")
import bigvgan as _bv
from bigvgan.env import AttrDict as _AD
class BigB(torch.nn.Module):
    def __init__(s, basis="mel8"):
        super().__init__(); d = f"{P}/hf_nvidia__bigvgan_base_22khz_80band"; h = _AD(json.load(open(f"{d}/config.json"))); h.num_mels = 82
        s.net = _bv.BigVGAN(h, use_cuda_kernel=False); sd = torch.load(f"{d}/bigvgan_generator.pt", map_location="cpu", weights_only=False)["generator"]
        wv, wg = sd.pop("conv_pre.weight_v"), sd.pop("conv_pre.weight_g"); w = wv * (wg / wv.flatten(1).norm(dim=1).view(-1, 1, 1)); w = torch.cat([w, torch.zeros(w.shape[0], 2, w.shape[2])], 1)
        miss = s.net.load_state_dict(sd, strict=False); assert all(k.startswith("conv_pre") for k in miss.missing_keys), miss
        torch.nn.utils.remove_weight_norm(s.net.conv_pre); s.net.conv_pre.weight.data.copy_(w); s.net.conv_pre.bias.data.copy_(sd["conv_pre.bias"]); s.c = "bigbase"; s.basis = basis
    def forward(s, mel, f0=None): return s.net(torch.cat([mel, f0], 1))[:, 0]

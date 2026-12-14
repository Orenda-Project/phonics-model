"""ROUND 9: --voc = a round 9 joint checkpoint (BigVGAN base, native 8 kHz mel; same file as --ac) or ck name. Synthesise the 47 sounds with an acoustic checkpoint + a round 7 vocoder (spark .venv-a). Same gate, natural lengths (r5), voice/method options as synth6.py.
 python -I synth7.py TAG --ac ../speaker_tiny/ck/ac_v5a.pt --voc s248 [--voice alice --method seedvc] [--f0res 20] [--q8] [--half] [--mel]
 --voc: sNNN (ck/sNNN.pt student, mel + F0) | bigvgan_base | bigvgan22 (pretrained, mel only; F0 and jitter are ignored) | tiny (round 5 vocoder vocQ1.pt, the baseline)
 --f0res: fixed-seed white pitch noise in cents (r6 recipe), only vocoders that take F0.   Writes audio/TAG/<sid>.wav and res/clips_TAG.jsonl"""
import os, sys, json, argparse, numpy as np, torch, torch.nn.functional as F, soundfile as sf
R = os.path.expanduser("~/kamal/phonics-model"); D2 = f"{R}/round2"; H8 = f"{D2}/speaker_r9"; ST = f"{D2}/speaker_tiny"; P = f"{D2}/speaker_r7/pretrained"
sys.path.insert(0, f"{P}/pylib_bigvgan"); sys.path.append(f"{D2}/speaker_r4/pylib_mpl"); sys.path.insert(0, ST); sys.path.insert(0, f"{H8}/scripts")
from common import *; from acoustic import Acoustic; from vocf0 import VocoderF0; import bigb9
ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--ac", required=True); ap.add_argument("--voc", required=True); ap.add_argument("--voice", default="alice"); ap.add_argument("--method", default="seedvc")
ap.add_argument("--gate", type=float, default=-8.5); ap.add_argument("--f0res", type=float, default=0.0); ap.add_argument("--q8", action="store_true"); ap.add_argument("--half", action="store_true"); ap.add_argument("--mel", action="store_true")
ap.add_argument("--sids", default=None, help="comma list; default all 47")
a = ap.parse_args(); dev = "cuda"
ck = torch.load(a.ac, map_location=dev, weights_only=False); am = Acoustic(len(ck["sids"]), len(ck["voices"]), len(ck["methods"]), ck["D"], ck["I"], dils=tuple(ck.get("dils", (1, 2, 4, 1, 2, 4))), f0=ck["f0"], glide=ck.get("glide", False)).to(dev); am.load_state_dict(ck["model"]); am.eval()
def quant(model):
    with torch.no_grad():
        for p in model.parameters():
            if a.q8 and p.dim() > 1: s = p.abs().amax(tuple(range(1, p.dim())), keepdim=True).clamp_min(1e-8) / 127; p.copy_((p / s).round().clamp(-127, 127) * s)
            elif a.half or a.q8: p.copy_(p.half().float())
takes_f0 = True
if a.voc == "tiny":
    vc = torch.load(f"{ST}/ck/vocQ1.pt", map_location=dev); voc = VocoderF0(harm=vc.get("harm", False)).to(dev); voc.load_state_dict(vc["voc"]); voc.eval(); run = lambda mel, f0: voc(mel, f0)
elif a.voc.startswith("bigvgan"):
    import bigvgan; from bigvgan.env import AttrDict
    nm = {"bigvgan_base": "bigvgan_base_22khz_80band", "bigvgan22": "bigvgan_v2_22khz_80band_256x"}[a.voc]; d = f"{P}/hf_nvidia__{nm}"; h = AttrDict(json.load(open(f"{d}/config.json"))); voc = bigvgan.BigVGAN(h, use_cuda_kernel=False)
    voc.load_state_dict(torch.load(f"{d}/bigvgan_generator.pt", map_location="cpu", weights_only=False)["generator"]); voc.remove_weight_norm(); voc = voc.to(dev).eval(); quant(voc); takes_f0 = False; run = lambda mel, f0: voc(mel)[:, 0]
else:
    vc = torch.load(a.voc if a.voc.startswith("/") else f"{H8}/ck/{a.voc}.pt", map_location=dev, weights_only=False); assert vc["c"] == "bigbase" and vc.get("mel") == "mel8"
    voc = bigb9.BigB("mel8").to(dev); voc.load_state_dict(vc["G"]); voc.eval(); quant(voc); run = lambda mel, f0: voc(mel, f0)
MU, SD = ck["MU"], ck["SD"]; nat = json.load(open(f"{ST}/export/final5/natural_lengths.json")); d = f"{H8}/audio/{a.tag}"; os.makedirs(d + "/mel", exist_ok=True); rows = []
for s in (a.sids.split(",") if a.sids else ck["sids"]):
    fr = 1 + round(nat[s] * SR / HOP)
    with torch.no_grad():
        m, _ = am(torch.tensor([[ck["sids"].index(s)]], device=dev), torch.tensor([[fr]], device=dev), torch.tensor([ck["voices"].index(a.voice)], device=dev), torch.tensor([ck["methods"].index(a.method)], device=dev))
        v = (m[:, NMEL + 1] > 0.5).float(); lf0 = m[:, NMEL] * v
        if a.f0res > 0 and takes_f0:
            g_ = torch.Generator(device="cpu").manual_seed(1234 + ck["sids"].index(s)); nz = torch.randn(lf0.shape, generator=g_).to(dev) * (a.f0res * 0.001155); lf0 = lf0 + nz * v
        mel = m[:, :NMEL] * SD + MU
        y = run(mel, torch.stack([lf0, v], 1)).float(); lv = mel.max(1).values; g = torch.sigmoid((lv - a.gate) * 3.0); g = F.pad(g, (1, 1), mode="replicate"); g = (g[:, :-2] + g[:, 1:-1] + g[:, 2:]) / 3.0
        y = y[:, :(fr - 1) * HOP] if y.shape[1] >= (fr - 1) * HOP else F.pad(y, (0, (fr - 1) * HOP - y.shape[1]))
        y = y * F.interpolate(g.unsqueeze(1), size=y.shape[-1], mode="linear", align_corners=True)[:, 0]; y = y[0].cpu().numpy()
    sf.write(f"{d}/{s}.wav", y, SR); rows.append({"row": a.tag, "sid": s, "path": f"{d}/{s}.wav"})
    if a.mel: np.save(f"{d}/mel/{s}.npy", np.concatenate([mel[0].cpu().numpy(), m[0, NMEL:NMEL + 2].cpu().numpy()], 0))
open(f"{H8}/res/clips_{a.tag}.jsonl", "w").writelines(json.dumps(r) + "\n" for r in rows); print(a.tag, len(rows))

"""Synthesise the 47 sounds with a round 6 acoustic checkpoint + the r5-export vocoder (vocQ1.pt), same gate, same natural lengths as round 5 (t5). spark .venv-a.
 python -I synth6.py TAG --ac ck/ac_r6real.pt [--voice rd_r001] [--method none] [--voc ../speaker_tiny/ck/vocQ1.pt] [--mel]   (--mel also saves the predicted 80-mel (denormalised log-mel) to audio/TAG/mel/<sid>.npy)
Writes audio/TAG/<sid>.wav, res/clips_TAG.jsonl"""
import os, sys, json, argparse, numpy as np, torch, torch.nn.functional as F, soundfile as sf
R = os.path.expanduser("~/kamal/phonics-model"); H = f"{R}/round2/speaker_r8"; ST = f"{R}/round2/speaker_tiny"
sys.path.insert(0, ST); from common import *; from acoustic import Acoustic; from vocf0 import VocoderF0
ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--ac", required=True); ap.add_argument("--voc", default=f"{ST}/ck/vocQ1.pt"); ap.add_argument("--voice", default="alice"); ap.add_argument("--method", default="seedvc"); ap.add_argument("--gate", type=float, default=-8.5); ap.add_argument("--mel", action="store_true"); ap.add_argument("--f0res", type=float, default=0.0, help="add white pitch noise, std in cents per 11.6 ms frame, voiced frames only (deterministic, seeded by sound index)"); ap.add_argument("--aspir", type=float, default=None, help="add high-passed (>2 kHz) noise to voiced frames at this level in dB below the local wave level (deterministic)")
a = ap.parse_args(); dev = "cuda"
P = lambda p: p if p.startswith("/") else f"{H}/{p}"
ck = torch.load(P(a.ac), map_location=dev); am = Acoustic(len(ck["sids"]), len(ck["voices"]), len(ck["methods"]), ck["D"], ck["I"], f0=ck["f0"], glide=ck.get("glide", False)).to(dev); am.load_state_dict(ck["model"]); am.eval()
vc = torch.load(a.voc, map_location=dev); voc = VocoderF0(harm=vc.get("harm", False)).to(dev); voc.load_state_dict(vc["voc"]); voc.eval()
MU, SD = ck["MU"], ck["SD"]; nat = json.load(open(f"{ST}/export/final5/natural_lengths.json")); d = f"{H}/audio/{a.tag}"; os.makedirs(d + "/mel", exist_ok=True); rows = []  # lengths above = r5 lengths (schwa, short-oo capped), same as the r5 export / t5
for s in ck["sids"]:
    fr = 1 + round(nat[s] * SR / HOP)
    with torch.no_grad():
        m, _ = am(torch.tensor([[ck["sids"].index(s)]], device=dev), torch.tensor([[fr]], device=dev), torch.tensor([ck["voices"].index(a.voice)], device=dev), torch.tensor([ck["methods"].index(a.method)], device=dev))
        v = (m[:, NMEL + 1] > 0.5).float(); lf0 = m[:, NMEL] * v
        if a.f0res > 0:
            g_ = torch.Generator(device="cpu").manual_seed(1234 + ck["sids"].index(s)); nz = torch.randn(lf0.shape, generator=g_).to(dev) * (a.f0res * 0.001155); lf0 = lf0 + nz * v
        mel = m[:, :NMEL] * SD + MU
        y = voc(mel, torch.stack([lf0, v], 1)); lv = mel.max(1).values; g = torch.sigmoid((lv - a.gate) * 3.0); g = F.pad(g, (1, 1), mode="replicate"); g = (g[:, :-2] + g[:, 1:-1] + g[:, 2:]) / 3.0
        if a.aspir is not None:
            from scipy.signal import butter, sosfilt
            yn = y[0].cpu().numpy(); rs = np.random.default_rng(99 + ck["sids"].index(s)); nz = sosfilt(butter(4, 2000, "highpass", fs=SR, output="sos"), rs.standard_normal(len(yn))).astype(np.float32)
            env = np.sqrt(np.convolve(yn ** 2, np.ones(512) / 512, "same")); vv = np.interp(np.arange(len(yn)), np.arange(v.shape[1]) * HOP, v[0].cpu().numpy()); nz = nz / (nz.std() + 1e-9) * env * (10 ** (-a.aspir / 20)) * vv; y = torch.tensor(yn + nz)[None].to(dev)
        y = y * F.interpolate(g.unsqueeze(1), size=y.shape[-1], mode="linear", align_corners=True)[:, 0]; y = y[0, :(fr - 1) * HOP].cpu().numpy()
    sf.write(f"{d}/{s}.wav", y, SR); rows.append({"row": a.tag, "sid": s, "path": f"{d}/{s}.wav"})
    if a.mel: np.save(f"{d}/mel/{s}.npy", np.concatenate([mel[0].cpu().numpy(), m[0, NMEL:NMEL + 2].cpu().numpy()], 0))
open(f"{H}/res/clips_{a.tag}.jsonl", "w").writelines(json.dumps(r) + "\n" for r in rows); print(a.tag, len(rows))

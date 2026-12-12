"""PyTorch synthesis of the 47 sounds with any acoustic checkpoint + any vocoder checkpoint (r4 format 'voc' or r5 format 'G'), with optional F0 smoothing and gate.
 python -I synth_py.py TAG --ac ../speaker_tiny/ck/ac_r13.pt --voc ../speaker_tiny/ck/vocQ1.pt [--f0smooth 15] [--f0const] [--gate -8.5] [--voices alice] [--stop_pad 0.45] [--seedvc]
Lengths = natural lengths (round 4 natural_lengths.json). --stop_pad S: stops/ch are natural length then silence-padded to S seconds (never stretched).
Writes audio/<TAG>/<voice>/<sid>[_pad].wav and res/clips_<TAG>.jsonl"""
import os, sys, json, argparse, numpy as np, torch, torch.nn.functional as F, soundfile as sf
R = os.path.expanduser("~/kamal/phonics-model"); H = f"{R}/round2/speaker_r5"; ST = f"{R}/round2/speaker_tiny"
sys.path.insert(0, f"{H}/scripts"); sys.path.insert(0, ST)
from voc_lib import *
from acoustic import Acoustic
NMEL = 80
ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("--ac", required=True); ap.add_argument("--voc", required=True); ap.add_argument("--f0smooth", type=int, default=0); ap.add_argument("--f0const", action="store_true")
ap.add_argument("--gate", type=float, default=-8.5); ap.add_argument("--voices", nargs="+", default=["alice"]); ap.add_argument("--stop_pad", type=float, default=0.0); ap.add_argument("--method", default="seedvc"); ap.add_argument("--nmel", type=int, default=80); ap.add_argument("--lengths", default=None)
a = ap.parse_args(); dev = "cuda"
def P(p): return p if p.startswith("/") else f"{H}/{p}" if os.path.exists(f"{H}/{p}") else f"{ST}/{p}" if os.path.exists(f"{ST}/{p}") else p
ck = torch.load(P(a.ac), map_location=dev); am = Acoustic(len(ck["sids"]), len(ck["voices"]), len(ck["methods"]), ck["D"], ck["I"], f0=ck["f0"], glide=ck.get("glide", False)).to(dev); am.load_state_dict(ck["model"]); am.eval()
vc = torch.load(P(a.voc), map_location=dev)
if "G" in vc:
    ar = vc["args"]; kw = dict(D=ar["D"], I=ar["I"], L=ar["L"], harm=not ar["noharm"]) if ar["arch"] == "vocos" else {"ch0": ar["ch0"]}; voc = build(ar["arch"], ar["nmel"], **kw).to(dev); voc.load_state_dict(vc["G"])
else:
    from vocf0 import VocoderF0; voc = VocoderF0(harm=vc.get("harm", False)).to(dev); voc.load_state_dict(vc["voc"])
voc.eval(); MU, SD = ck["MU"], ck["SD"]; sids = ck["sids"]; nat = json.load(open(a.lengths or f"{R}/round2/speaker_r4/natural_lengths.json")); STOPS = {"stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"}
def smooth(lf0, v, K):
    k = K | 1; num = F.avg_pool1d((lf0 * v).unsqueeze(1), k, 1, k // 2, count_include_pad=False)[:, 0]; den = F.avg_pool1d(v.unsqueeze(1), k, 1, k // 2, count_include_pad=False)[:, 0]
    return num / den.clamp(min=1e-3) * v
rows = []
for vo in a.voices:
    d = f"{H}/audio/{a.tag}/{vo}"; os.makedirs(d, exist_ok=True)
    for s in sids:
        fr = 1 + round(nat[s] * SR / HOP)
        with torch.no_grad():
            m, _ = am(torch.tensor([[sids.index(s)]], device=dev), torch.tensor([[fr]], device=dev), torch.tensor([ck["voices"].index(vo)], device=dev), torch.tensor([ck["methods"].index(a.method)], device=dev))
            v = (m[:, NMEL + 1] > 0.5).float(); lf0 = m[:, NMEL] * v
            if a.f0const and v.sum() > 0: lf0 = (lf0.sum() / v.sum()) * v
            elif a.f0smooth: lf0 = smooth(lf0, v, a.f0smooth)
            y = voc(m[:, :NMEL] * SD + MU, torch.stack([lf0, v], 1))
            if a.gate is not None:
                lv = (m[:, :NMEL] * SD + MU).max(1).values; g = torch.sigmoid((lv - a.gate) * 3.0); g = F.pad(g, (1, 1), mode="replicate"); g = (g[:, :-2] + g[:, 1:-1] + g[:, 2:]) / 3.0
                y = y * F.interpolate(g.unsqueeze(1), size=y.shape[-1], mode="linear", align_corners=True)[:, 0]
            y = y[0, :(fr - 1) * HOP].cpu().numpy()
        nm = s
        if a.stop_pad and s in STOPS: y = np.pad(y, (0, max(0, int(a.stop_pad * SR) - len(y)))); nm = s
        sf.write(f"{d}/{nm}.wav", y, SR); rows.append({"row": f"{a.tag}_{vo}" if len(a.voices) > 1 else a.tag, "sid": s, "path": f"{d}/{nm}.wav"})
with open(f"{H}/res/clips_{a.tag}.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print(a.tag, len(rows))

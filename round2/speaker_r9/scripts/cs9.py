"""Copy-synthesis (real clip -> its mel [+F0] -> vocoder) for the round 9 clip sets, + mel L1 and high-band share. spark .venv-a, GPU.
  python -I cs9.py TAG MODE [sets...]      MODE = native            : pretrained BigVGAN base, its own 8 kHz-fmax mel, no F0 (untouched)
                                                  nat82:CK          : BigVGAN base 82-channel (8 kHz mel + 2 pitch channels), checkpoint CK (key G, 'mode'=mel8)
                                                  ck:CK             : a project checkpoint (key G; 'bigbase' = BigVGAN base on the 11 kHz project mel + F0, else student GenS)
  -> audio/cs_TAG_<set>/<sid>.wav, res/clips_cs_TAG_<set>.jsonl, res/cs9_TAG.json (mean mel L1 on the 11 kHz and 8 kHz mels, high-band shares)"""
import os, sys, json, numpy as np, soundfile as sf, torch, librosa
R = os.path.expanduser("~/kamal/phonics-model"); D2 = f"{R}/round2"; H = f"{D2}/speaker_r9"; ST = f"{D2}/speaker_tiny"; P = f"{D2}/speaker_r7/pretrained"
sys.path.insert(0, ST); sys.path.insert(0, f"{H}/scripts"); sys.path.insert(0, f"{P}/pylib_bigvgan"); sys.path.append(f"{D2}/speaker_r4/pylib_mpl")
from common import MelFE, pad256; from vocf0 import f0_track; from mel8 import MelFE8
tag, mode = sys.argv[1], sys.argv[2]; sets = sys.argv[3:] or ["real_human", "real_rc", "chaski_test", "web_val"]; dev = "cuda"
m11, m8 = MelFE().to(dev), MelFE8().to(dev)
import bigvgan; from bigvgan.env import AttrDict
def big(n82):
    d = f"{P}/hf_nvidia__bigvgan_base_22khz_80band"; h = AttrDict(json.load(open(f"{d}/config.json"))); g = bigvgan.BigVGAN(h, use_cuda_kernel=False); g.load_state_dict(torch.load(f"{d}/bigvgan_generator.pt", map_location="cpu", weights_only=False)["generator"]); g.remove_weight_norm(); return g.to(dev).eval()
if mode == "native":
    g = big(False); run = lambda y: g(m8(y)[:, :, :-1])[0, 0]; basis = "mel8"
elif mode.startswith("nat82:") or mode.startswith("ck:"):
    c = torch.load(mode.split(":", 1)[1], map_location=dev, weights_only=False)
    if c["c"] == "bigbase":
        from bigb9 import BigB
        basis = c.get("mel", "mel11"); G = BigB(basis).to(dev); G.load_state_dict(c["G"]); G.eval(); mf = m8 if basis == "mel8" else m11
        def run(y):
            mel = mf(y); f0 = f0_track(y[0].cpu().numpy(), mel.shape[2])[None].to(dev); return G(mel, f0)[0]
    else:
        from voc7 import GenS; G = GenS(c["c"]).to(dev); G.load_state_dict(c["G"]); G.eval(); basis = "mel11"
        def run(y):
            mel = m11(y); f0 = f0_track(y[0].cpu().numpy(), mel.shape[2])[None].to(dev); return G(mel, f0)[0]
    if mode.startswith("ck:") or True: print("step", c.get("step"), "basis", basis)
def share(y):
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256)) ** 2; e = S.sum(0); a = e > e.max() * 1e-3
    if a.sum() < 2: return None
    f = np.fft.rfftfreq(1024, 1 / 22050); Pp = S[:, a].sum(1); return float(Pp[f >= 3000].sum() / Pp.sum()), float(Pp[f >= 6000].sum() / Pp.sum())
summ = {}
for st in sets:
    d = f"{H}/audio/cs_{tag}_{st}"; os.makedirs(d, exist_ok=True); out = []; l11, l8, hb, hbr = [], [], [], []
    for r in map(json.loads, open(f"{H}/res/clips_{st}.jsonl")):
        y, sr = sf.read(r["path"], dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
        if sr != 22050: y = librosa.resample(y, orig_sr=sr, target_sr=22050)
        L = len(y); y = pad256(y)
        with torch.no_grad():
            yt = torch.tensor(y)[None].to(dev); w = run(yt)[:L].float(); wp = torch.nn.functional.pad(w, (0, len(y) - L))[None]
            a11, b11 = m11(yt), m11(wp); a8, b8 = m8(yt), m8(wp); l11.append(float((a11 - b11).abs().mean())); l8.append(float((a8 - b8).abs().mean()))
        wn = np.clip(w.cpu().numpy(), -1, 1).astype(np.float32); p = f"{d}/{r['sid']}__{len(out)}.wav"; sf.write(p, wn, 22050); out.append({**r, "row": f"cs_{tag}_{st}", "path": p, "ref": r["path"]})
        s1, s0 = share(wn), share(y[:L]); 
        if s1 and s0: hb.append(s1); hbr.append(s0)
    open(f"{H}/res/clips_cs_{tag}_{st}.jsonl", "w").writelines(json.dumps(o) + "\n" for o in out)
    summ[st] = {"n": len(out), "mel11_L1": float(np.mean(l11)), "mel8_L1": float(np.mean(l8)), "gt3k_out": float(np.median([x[0] for x in hb])), "gt6k_out": float(np.median([x[1] for x in hb])), "gt3k_real": float(np.median([x[0] for x in hbr])), "gt6k_real": float(np.median([x[1] for x in hbr]))}
    print(tag, st, summ[st], flush=True)
json.dump(summ, open(f"{H}/res/cs9_{tag}.json", "w"), indent=1)

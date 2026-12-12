"""Round 4 copy (adds VCTK clean-speech mix, stop emphasis, short-window STFT loss). Fine-tune the vocoder with pitch input (VocoderF0).
 python train_voc_f0.py --init ck/voc_pre_s8k.pt --out ck/vocf0.pt --steps 6000"""
import argparse, pickle, time, numpy as np, torch, torch.nn.functional as F
from common import *
from vocf0 import VocoderF0, f0_track
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--init", required=True); ap.add_argument("--steps", type=int, default=6000)
ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--bs", type=int, default=24); ap.add_argument("--seg", type=int, default=8192)
ap.add_argument("--libri_frac", type=float, default=0.6); ap.add_argument("--init_f0", action="store_true", help="--init is already a VocoderF0 checkpoint")
ap.add_argument("--vctk_frac", type=float, default=0.0); ap.add_argument("--short_w", type=float, default=0.0); ap.add_argument("--stop_p", type=float, default=1.0); ap.add_argument("--hbank", action="store_true"); ap.add_argument("--harm", type=float, default=0.0); ap.add_argument("--data", default="data/items.pkl")
a = ap.parse_args(); dev = "cuda"; torch.backends.cudnn.benchmark = True
torch.manual_seed(0); rng = np.random.default_rng(0)
pcm = np.asarray(np.load("data/libri_pcm.npy", mmap_mode="r")); off = np.load("data/libri_off.npy")
lf0 = np.load("data/libri_f0.npy"); foff = np.load("data/libri_f0_off.npy")
if a.vctk_frac > 0:
    vpcm = np.asarray(np.load("data/vctk_pcm.npy", mmap_mode="r")); voff = np.load("data/vctk_off.npy"); vf0 = np.load("data/vctk_f0.npy"); vfoff = np.load("data/vctk_f0_off.npy")
d = pickle.load(open(a.data, "rb")); ours = []; STP = {"stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"}; ow = []
for it in d["items"]:
    if it["split"] == "train":
        y = pad256(it["wav"]); ours.append((y, f0_track(y, 1 + len(y) // HOP).numpy())); ow.append(a.stop_p if it["sid"] in STP else 1.0)
ow = np.array(ow) / np.sum(ow)
print("our train clips", len(ours), flush=True)
NS = a.seg // HOP + 1
voc = VocoderF0(harm=a.hbank).to(dev); mfe = MelFE().to(dev); D = MRD().to(dev)
ck = torch.load(a.init, map_location=dev)
if a.init_f0: voc.load_state_dict(ck["voc"], strict=False)
else: voc.load_mel_only({k: v.cpu() for k, v in ck["voc"].items()}); voc.to(dev)
D.load_state_dict(ck["D"]); print("params", count(voc), flush=True)
og = torch.optim.AdamW(voc.parameters(), a.lr, betas=(0.8, 0.9)); od = torch.optim.AdamW(D.parameters(), a.lr, betas=(0.8, 0.9))
sched = lambda o: torch.optim.lr_scheduler.LambdaLR(o, lambda s: min(1, (s + 1) / 300) * (0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)) * 0.95 + 0.05))
sg, sd = sched(og), sched(od)


def batch():
    segs, f0s = [], []
    for _ in range(a.bs):
        u = rng.random()
        if a.vctk_frac > 0 and u < a.vctk_frac:
            i = rng.integers(len(voff) - 1); n = voff[i + 1] - voff[i]
            if n < a.seg + HOP: continue
            k = rng.integers((n - a.seg) // HOP + 1); o = voff[i] + k * HOP
            s = vpcm[o:o + a.seg].astype(np.float32) / 32768; ff = vf0[:, vfoff[i] + k: vfoff[i] + k + NS].astype(np.float32)
        elif u >= a.vctk_frac + (1 - a.vctk_frac) * a.libri_frac:
            y, f = ours[rng.choice(len(ours), p=ow)]
            if len(y) >= a.seg:
                k = rng.integers((len(y) - a.seg) // HOP + 1); s = y[k * HOP:k * HOP + a.seg]; ff = f[:, k:k + NS]
            else:
                j = rng.integers(0, (a.seg - len(y)) // HOP + 1); s = np.zeros(a.seg, np.float32); s[j * HOP:j * HOP + len(y)] = y
                ff = np.zeros((2, NS), np.float32); n = min(f.shape[1], NS - j); ff[:, j:j + n] = f[:, :n]
        else:
            i = rng.integers(len(off) - 1); n = off[i + 1] - off[i]
            if n < a.seg + HOP: continue
            k = rng.integers((n - a.seg) // HOP + 1); o = off[i] + k * HOP
            s = pcm[o:o + a.seg].astype(np.float32) / 32768; ff = lf0[:, foff[i] + k: foff[i] + k + NS].astype(np.float32)
        if ff.shape[1] < NS: continue
        g = 10 ** (rng.uniform(-8, 3) / 20); segs.append(s * g); f0s.append(ff)
    return torch.tensor(np.stack(segs)).to(dev), torch.tensor(np.stack(f0s)).to(dev)

t0 = time.time()
for step in range(a.steps):
    y, f0 = batch(); mel = mfe(y)
    yh = fit(voc(mel, f0), y.shape[1])
    lm = F.l1_loss(mfe(yh), mel); ls = mr_stft(yh, y); loss = 45 * lm + 5 * ls
    if a.harm > 0: loss = loss + a.harm * mr_stft(yh, y, sizes=(2048,))
    if a.short_w > 0: loss = loss + a.short_w * mr_stft(yh, y, sizes=(64, 128))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        dr = D(y); dg_d = D(yh.detach())
        ld = sum(((1 - r[0].float()) ** 2).mean() + (g[0].float() ** 2).mean() for r, g in zip(dr, dg_d))
    od.zero_grad(); ld.backward(); od.step(); sd.step()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        dg = D(yh); lg = sum(((1 - g[0].float()) ** 2).mean() for g in dg)
        fm = sum(sum(F.l1_loss(gf.float(), rf.detach().float()) for gf, rf in zip(g[1], r[1])) for r, g in zip(dr, dg))
    loss = loss + lg + 2 * fm
    og.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(voc.parameters(), 5.0); og.step(); sg.step()
    if step % 200 == 0: print(f"step {step} mel {lm.item():.3f} stft {ls.item():.3f} t {time.time()-t0:.0f}s", flush=True)
    if step % 1000 == 999 or step == a.steps - 1: torch.save({"voc": voc.state_dict(), "D": D.state_dict(), "step": step, "harm": a.hbank}, a.out)
print("done")

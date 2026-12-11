"""Train / fine-tune the small vocoder. Mel L1 + multi-res STFT + small MRD GAN (LSGAN) + feature matching.
  python train_voc.py --out ck/voc_pre.pt --steps 30000                         (pretrain on LibriTTS)
  python train_voc.py --init ck/voc_pre.pt --ours data/items.pkl --out ck/voc_ft.pt --steps 4000 --lr 1e-4"""
import argparse, pickle, time, numpy as np, torch, torch.nn.functional as F
from common import *
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--init"); ap.add_argument("--ours"); ap.add_argument("--steps", type=int, default=20000)
ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--bs", type=int, default=24); ap.add_argument("--seg", type=int, default=8192)
ap.add_argument("--gan_start", type=int, default=2000); ap.add_argument("--libri_frac", type=float, default=1.0)
ap.add_argument("--acmel", help="ck of acoustic model: also train on its predicted mels (stage A5)")
a = ap.parse_args()
dev = "cuda"; torch.backends.cudnn.benchmark = True
torch.manual_seed(0); rng = np.random.default_rng(0)
pcm = np.load("data/libri_pcm.npy", mmap_mode="r"); off = np.load("data/libri_off.npy")
pcm = np.asarray(pcm)
ours = None
if a.ours:
    d = pickle.load(open(a.ours, "rb"))
    ours = [it["wav"] for it in d["items"] if it["split"] == "train"]
    print("our train clips", len(ours))
voc = Vocoder().to(dev); mfe = MelFE().to(dev); D = MRD().to(dev)
if a.init:
    ck = torch.load(a.init, map_location=dev); voc.load_state_dict(ck["voc"]); D.load_state_dict(ck["D"])
print("vocoder params", count(voc), "disc", count(D), flush=True)
og = torch.optim.AdamW(voc.parameters(), a.lr, betas=(0.8, 0.9)); od = torch.optim.AdamW(D.parameters(), a.lr, betas=(0.8, 0.9))
sched = lambda o: torch.optim.lr_scheduler.LambdaLR(o, lambda s: min(1, (s + 1) / 500) * (0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)) * 0.95 + 0.05))
sg, sd = sched(og), sched(od)


def batch():
    segs = []
    for _ in range(a.bs):
        if ours is not None and rng.random() > a.libri_frac:
            y = ours[rng.integers(len(ours))]
            if len(y) >= a.seg:
                o = rng.integers(len(y) - a.seg + 1); s = y[o:o + a.seg]
            else:  # short clip: random offset inside zero pad (silence context, like synthesis)
                s = np.zeros(a.seg, np.float32); o = rng.integers(0, a.seg - len(y) + 1); s[o:o + len(y)] = y
            s = s.astype(np.float32)
        else:
            i = rng.integers(len(off) - 1); n = off[i + 1] - off[i]
            if n < a.seg: continue
            o = off[i] + rng.integers(n - a.seg + 1); s = pcm[o:o + a.seg].astype(np.float32) / 32768
        s = s * (10 ** (rng.uniform(-8, 3) / 20))
        segs.append(s)
    return torch.tensor(np.stack(segs)).to(dev)

t0 = time.time()
for step in range(a.steps):
    y = batch(); mel = mfe(y)
    yh = fit(voc(mel), y.shape[1])
    lm = F.l1_loss(mfe(yh), mel); ls = mr_stft(yh, y)
    loss = 45 * lm + 5 * ls
    if step >= a.gan_start:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            dr = D(y); dg_d = D(yh.detach())
            ld = sum(((1 - r[0].float()) ** 2).mean() + (g[0].float() ** 2).mean() for r, g in zip(dr, dg_d))
        od.zero_grad(); ld.backward(); od.step(); sd.step()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            dg = D(yh)
            lg = sum(((1 - g[0].float()) ** 2).mean() for g in dg)
            fm = sum(sum(F.l1_loss(gf.float(), rf.detach().float()) for gf, rf in zip(g[1], r[1])) for r, g in zip(dr, dg))
        loss = loss + 1.0 * lg + 2.0 * fm
    og.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(voc.parameters(), 5.0); og.step(); sg.step()
    if step % 200 == 0:
        print(f"step {step} mel {lm.item():.3f} stft {ls.item():.3f} t {time.time()-t0:.0f}s", flush=True)
    if step % 2000 == 1999 or step == a.steps - 1:
        torch.save({"voc": voc.state_dict(), "D": D.state_dict(), "step": step}, a.out)
print("done")

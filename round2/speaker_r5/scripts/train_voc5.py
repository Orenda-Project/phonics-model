"""Round 5 vocoder trainer (GAN: MPD + MSD + multi-resolution spectrogram discriminators, mel L1 + MR-STFT + feature matching).
 python -I train_voc5.py --name hifi_v3 --arch hifi --steps 20000
Data mix (all 22.05 kHz): VCTK (all speakers, data/vctk2_*), Hi-Fi TTS clean (data/hifi_*), LibriTTS dev-clean (round 4), our converted clips (stops/ch x3). Our REAL clips (the 315 evaluation clips) are never trained on.
Resumes from ck/<name>.pt if present (checkpoint every 1000 steps)."""
import argparse, os, sys, json, pickle, time, math, numpy as np, torch, torch.nn.functional as F
R = os.path.expanduser("~/kamal/phonics-model"); H = f"{R}/round2/speaker_r5"; ST = f"{R}/round2/speaker_tiny"
sys.path.insert(0, f"{H}/scripts"); from voc_lib import *
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--arch", default="vocos"); ap.add_argument("--D", type=int, default=160); ap.add_argument("--I", type=int, default=448); ap.add_argument("--L", type=int, default=8)
ap.add_argument("--ch0", type=int, default=256); ap.add_argument("--nmel", type=int, default=80); ap.add_argument("--steps", type=int, default=20000); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--seg", type=int, default=8192)
ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--dw", type=float, default=0.5); ap.add_argument("--noharm", action="store_true"); ap.add_argument("--w", default="0.25,0.30,0.20,0.25", help="vctk,hifi,libri,ours")
ap.add_argument("--init", default=None); ap.add_argument("--items", default=f"{ST}/data/items6.pkl")
a = ap.parse_args(); dev = "cuda"; torch.manual_seed(0); rng = np.random.default_rng(0)
os.makedirs(f"{H}/ck", exist_ok=True); CK = f"{H}/ck/{a.name}.pt"
def ld(pcm, off, f0, foff, base):
    return dict(pcm=np.load(f"{base}{pcm}", mmap_mode="r"), off=np.load(f"{base}{off}"), f0=np.load(f"{base}{f0}", mmap_mode="r"), foff=np.load(f"{base}{foff}"))
src = []
for nm, base, names in (("vctk", f"{H}/data/", ("vctk2_pcm.npy", "vctk2_off.npy", "vctk2_f0.npy", "vctk2_f0_off.npy")) if os.path.exists(f"{H}/data/vctk2_f0_off.npy") else ("vctk", f"{ST}/data/", ("vctk_pcm.npy", "vctk_off.npy", "vctk_f0.npy", "vctk_f0_off.npy")), ("hifi", f"{H}/data/", ("hifi_pcm.npy", "hifi_off.npy", "hifi_f0.npy", "hifi_f0_off.npy")), ("libri", f"{ST}/data/", ("libri_pcm.npy", "libri_off.npy", "libri_f0.npy", "libri_f0_off.npy"))):
    if os.path.exists(base + names[0]): src.append(ld(*names, base))
    else: src.append(None); print("MISSING", nm, flush=True)
d = pickle.load(open(a.items, "rb")); STP = {"stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"}; ours, ow = [], []
for it in d["items"]:
    if it["split"] == "train" and it["kind"] == "converted":
        y = pad256(it["wav"]); ours.append((y, f0_track(y, 1 + len(y) // HOP).numpy())); ow.append(3.0 if it["sid"] in STP else 1.0)
ow = np.array(ow) / np.sum(ow); print("our converted clips", len(ours), flush=True)
wts = np.array([float(x) for x in a.w.split(",")])
for i in range(3):
    if src[i] is None: wts[i] = 0
wts /= wts.sum(); print("mix", wts, flush=True)
NS = a.seg // HOP + 1
kw = dict(D=a.D, I=a.I, L=a.L, harm=not a.noharm) if a.arch == "vocos" else ({"ch0": a.ch0} if a.arch != "vocos" else {})
G = build(a.arch, a.nmel, **kw).to(dev); Ds = Discs(a.dw).to(dev); mfe = Mel(a.nmel).to(dev); mfe_ref = Mel(80).to(dev)
print("params G", count(G), "D", count(Ds), flush=True)
og = torch.optim.AdamW(G.parameters(), a.lr, betas=(0.8, 0.9)); od = torch.optim.AdamW(Ds.parameters(), a.lr, betas=(0.8, 0.9))
mk = lambda o: torch.optim.lr_scheduler.LambdaLR(o, lambda s: min(1, (s + 1) / 300) * (0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)) * 0.95 + 0.05))
sg, sd = mk(og), mk(od); step0 = 0
if os.path.exists(CK):
    c = torch.load(CK, map_location=dev); G.load_state_dict(c["G"]); Ds.load_state_dict(c["D"]); og.load_state_dict(c["og"]); od.load_state_dict(c["od"]); step0 = c["step"] + 1
    for _ in range(step0): sg.step(); sd.step()
    print("resumed at", step0, flush=True)
elif a.init:
    c = torch.load(a.init, map_location=dev); print("init from", a.init, G.load_state_dict(c["G"] if "G" in c else c["voc"], strict=False), flush=True)


def seg_from(s, i0=None):
    i = rng.integers(len(s["off"]) - 1); n = s["off"][i + 1] - s["off"][i]
    if n < a.seg + HOP: return None
    k = rng.integers((n - a.seg) // HOP + 1); o = s["off"][i] + k * HOP
    ff = np.asarray(s["f0"][:, s["foff"][i] + k: s["foff"][i] + k + NS]).astype(np.float32)
    return np.asarray(s["pcm"][o:o + a.seg]).astype(np.float32) / 32768, ff


def batch():
    segs, f0s = [], []
    while len(segs) < a.bs:
        u = rng.choice(4, p=wts)
        if u < 3:
            r = seg_from(src[u])
            if r is None: continue
            s, ff = r
        else:
            y, f = ours[rng.choice(len(ours), p=ow)]
            if len(y) >= a.seg:
                k = rng.integers((len(y) - a.seg) // HOP + 1); s = y[k * HOP:k * HOP + a.seg]; ff = f[:, k:k + NS]
            else:
                j = rng.integers(0, (a.seg - len(y)) // HOP + 1); s = np.zeros(a.seg, np.float32); s[j * HOP:j * HOP + len(y)] = y; ff = np.zeros((2, NS), np.float32); n = min(f.shape[1], NS - j); ff[:, j:j + n] = f[:, :n]
        if ff.shape[1] < NS: continue
        g = 10 ** (rng.uniform(-8, 3) / 20); segs.append(s * g); f0s.append(ff)
    return torch.tensor(np.stack(segs)).to(dev), torch.tensor(np.stack(f0s)).to(dev)


# fixed monitor set: 24 real evaluation clips, whole clips, mel L1 only (monitor, never trained on)
mon = []
import soundfile as sf, librosa
man = [json.loads(l) for l in open(f"{R}/round2/data/manifest.jsonl")]; rr = [m for m in man if m["kind"] == "real"]; rs = np.random.default_rng(1)
for m in [rr[i] for i in rs.choice(len(rr), 24, replace=False)]:
    y, sr = sf.read(f"{R}/round2/data/{m['path']}", dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    if sr != SR: y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    y = pad256(y); mon.append((torch.tensor(y)[None].to(dev), f0_track(y, 1 + len(y) // HOP)[None].to(dev)))
def monitor():
    G.eval(); t = 0
    with torch.no_grad():
        for y, f in mon: t += F.l1_loss(mfe(fit(G(mfe(y), f), y.shape[1])), mfe(y)).item()
    G.train(); return t / len(mon)

G.train(); t0 = time.time(); acc = {}
for step in range(step0, a.steps):
    y, f0 = batch(); mel = mfe(y); yh = fit(G(mel, f0), y.shape[1])
    with torch.autocast("cuda", dtype=torch.bfloat16):
        dr = Ds(y); dg = Ds(yh.detach())
        ld = sum(((1 - r[0].float()) ** 2).mean() + (g[0].float() ** 2).mean() for r, g in zip(dr, dg))
    od.zero_grad(); ld.backward(); torch.nn.utils.clip_grad_norm_(Ds.parameters(), 10.0); od.step(); sd.step()
    lm = F.l1_loss(mfe_ref(yh), mfe_ref(y)); ls = mr_stft(yh, y); lsh = mr_stft(yh, y, sizes=(64, 128))
    with torch.autocast("cuda", dtype=torch.bfloat16):
        dg = Ds(yh); lg = sum(((1 - g[0].float()) ** 2).mean() for g in dg)
        fm = sum(sum(F.l1_loss(gf.float(), rf.detach().float()) for gf, rf in zip(g[1], r[1])) / max(1, len(g[1])) for r, g in zip(dr, dg))
    loss = 45 * lm + 5 * ls + 1.0 * lsh + lg + 2 * fm * (1.0)
    og.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(G.parameters(), 5.0); og.step(); sg.step()
    for k, v in (("mel", lm), ("stft", ls), ("d", ld), ("g", lg), ("fm", fm)): acc[k] = acc.get(k, 0) + v.item()
    if step % 200 == 199:
        print(f"step {step} " + " ".join(f"{k} {v / 200:.3f}" for k, v in acc.items()) + f" t {time.time() - t0:.0f}s", flush=True); acc = {}
    if step % 1000 == 999 or step == a.steps - 1:
        torch.save({"G": G.state_dict(), "D": Ds.state_dict(), "og": og.state_dict(), "od": od.state_dict(), "step": step, "args": vars(a)}, CK + ".tmp"); os.replace(CK + ".tmp", CK)
        if step % 2000 == 1999 or step == a.steps - 1: print(f"MONITOR step {step} real-clip mel L1 {monitor():.4f}", flush=True)
print("done", flush=True)

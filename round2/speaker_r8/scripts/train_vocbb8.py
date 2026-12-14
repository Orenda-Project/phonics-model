"""Round 7: train a student vocoder (voc7.GenS) on clean speech + our isolated-sound clips, with the PRETRAINED BigVGAN v2 discriminators (MPD + CQT, MIT) as the
discriminators (warm start, trained on): LS-GAN + feature matching + mel L1 + multi-resolution STFT. Restartable: --name N resumes ck/N.pt (generator, D, optimisers, step, rng seed by step).
 spark: nohup ~/kamal/phonics-model/.venv-a/bin/python -I train_voc7.py --name s248 --c 248 --steps 30000 > logs/s248.log 2>&1 &
Data (public-safe default): LibriTTS + VCTK (22.05 kHz arrays from round 3 prep) + our clips with split train, EXCLUDING everything whose collection is readingcraft.  --internal adds ReadingCraft clips (then the model is INTERNAL ONLY).
--teacher_frac: share of the batch where the target wave is the teacher (BigVGAN v2) output instead of the real wave (distillation; teacher runs in bf16)."""
import os, sys, argparse, pickle, time, math, json, numpy as np, torch, torch.nn.functional as F
R = os.path.expanduser("~/kamal/phonics-model"); D2 = f"{R}/round2"; H7 = f"{D2}/speaker_r8"; ST = f"{D2}/speaker_tiny"; P = f"{D2}/speaker_r7/pretrained"
sys.path.insert(0, f"{P}/pylib_bigvgan"); sys.path.append(f"{D2}/speaker_r4/pylib_mpl"); sys.path.append(f"{P}/pylib_nnaudio"); sys.path.insert(0, ST); sys.path.insert(0, f"{H7}/scripts")
from common import MelFE, pad256, mr_stft, HOP, SR
from vocf0 import f0_track
from voc7 import GenS, count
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
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--c", type=int, default=248); ap.add_argument("--steps", type=int, default=30000)
ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--bs", type=int, default=16); ap.add_argument("--seg", type=int, default=8192)
ap.add_argument("--internal", action="store_true"); ap.add_argument("--teacher_frac", type=float, default=0.0); ap.add_argument("--ours_frac", type=float, default=0.35)
ap.add_argument("--prune_init", action="store_true", help="c < 512: initialise by channel-pruning the pretrained HiFi-GAN UNIVERSAL_V1 (see voc7.prune_state)"); ap.add_argument("--init_hifigan", action="store_true", help="c must be 512: initialise from the pretrained HiFi-GAN UNIVERSAL_V1 generator (80-mel inputs; the 2 pitch channels start at zero)"); ap.add_argument("--init", default=None, help="generator init from another ck (same c)"); ap.add_argument("--lr_d", type=float, default=1e-4); ap.add_argument("--save_every", type=int, default=1000)
ap.add_argument("--extra", default=None, help="pickle with list of (mel[80,F] ln, f0[2,F], teacher_wave) pairs mixed in (predicted-mel fine-tune)"); ap.add_argument("--extra_frac", type=float, default=0.0)
ap.add_argument("--d_every", type=int, default=2, help="update the discriminators every N generator steps"); ap.add_argument("--blur_p", type=float, default=0.0, help="share of batch items whose INPUT mel is degraded like the acoustic model output (time/freq Gaussian smoothing + shrink toward the band mean; see blur_calib.py); loss still against the clean mel/wave"); ap.add_argument("--no_d", action="store_true", help="skip discriminators (mel/STFT loss only; for speed tests)"); ap.add_argument("--kaggle", action="store_true"); ap.add_argument("--bench", type=int, default=0)
a = ap.parse_args(); dev = "cuda"; torch.backends.cudnn.benchmark = True
CK = f"{H7}/ck/{a.name}.pt"; rng = np.random.default_rng(1000)
# ---------------------------------------------------------------- data
def arr(n): return np.asarray(np.load(f"{ST}/data/{n}_pcm.npy", mmap_mode="r")), np.load(f"{ST}/data/{n}_off.npy"), np.load(f"{ST}/data/{n}_f0.npy"), np.load(f"{ST}/data/{n}_f0_off.npy")
LB, VC = arr("libri"), arr("vctk")
ours = []
d = pickle.load(open(f"{ST}/data/items8.pkl", "rb"))
for it in d["items"]:
    if it["split"] != "train": continue
    if it["coll"] == "readingcraft" and not a.internal: continue
    y = pad256(it["wav"]); ours.append((y, f0_track(y, 1 + len(y) // HOP).numpy()))
if a.kaggle:
    for it in pickle.load(open(f"{H7}/ck/items_kaggle.pkl", "rb")): y = pad256(it["wav"]); ours.append((y, f0_track(y, 1 + len(y) // HOP).numpy()))
print("ours", len(ours), "internal" if a.internal else "public-safe", flush=True)
NS = a.seg // HOP + 1
def crop(y, f):
    if len(y) >= a.seg:
        k = rng.integers((len(y) - a.seg) // HOP + 1); return y[k * HOP:k * HOP + a.seg], f[:, k:k + NS]
    j = rng.integers(0, (a.seg - len(y)) // HOP + 1); s = np.zeros(a.seg, np.float32); s[j * HOP:j * HOP + len(y)] = y
    ff = np.zeros((2, NS), np.float32); n = min(f.shape[1], NS - j); ff[:, j:j + n] = f[:, :n]; return s, ff
def from_arr(A):
    pcm, off, lf0, foff = A
    while True:
        i = rng.integers(len(off) - 1); n = off[i + 1] - off[i]
        if n < a.seg + HOP: continue
        k = rng.integers((n - a.seg) // HOP + 1); o = off[i] + k * HOP
        return pcm[o:o + a.seg].astype(np.float32) / 32768, lf0[:, foff[i] + k: foff[i] + k + NS].astype(np.float32)
extra = pickle.load(open(a.extra, "rb")) if a.extra else None
def batch():
    segs, f0s, ex = [], [], []
    for _ in range(a.bs):
        r = rng.random()
        if extra is not None and r < a.extra_frac:
            m, f, w = extra[rng.integers(len(extra))]; F_ = m.shape[1]
            if F_ < NS: continue
            k = rng.integers(F_ - NS + 1); segs.append(w[k * HOP:k * HOP + a.seg]); f0s.append(f[:, k:k + NS]); ex.append(m[:, k:k + NS]); continue
        if r < a.extra_frac + a.ours_frac: s, ff = crop(*ours[rng.integers(len(ours))])
        else: s, ff = from_arr(LB if rng.random() < 0.7 else VC)
        if ff.shape[1] < NS or len(s) < a.seg: continue
        g = 10 ** (rng.uniform(-8, 3) / 20); segs.append(s * g); f0s.append(ff); ex.append(None)
    return segs, f0s, ex
# ---------------------------------------------------------------- models
G = BigB().to(dev); mfe = MelFE().to(dev); print("student params", count(G), "fp16 MB", count(G) * 2 / 1e6, flush=True)
mpd = mrd = None
if not a.no_d:
    import bigvgan
    from bigvgan.env import AttrDict
    from bigvgan.discriminators import MultiPeriodDiscriminator, MultiScaleSubbandCQTDiscriminator
    h = AttrDict(json.load(open(f"{P}/hf_nvidia__bigvgan_v2_22khz_80band_256x/config.json")))
    mpd = MultiPeriodDiscriminator(h).to(dev); mrd = MultiScaleSubbandCQTDiscriminator(h).to(dev)
    sd = torch.load(f"{P}/hf_nvidia__bigvgan_v2_22khz_80band_256x/bigvgan_discriminator_optimizer.pt", map_location="cpu", weights_only=False)
    mpd.load_state_dict(sd["mpd"]); mrd.load_state_dict(sd["mrd"]); del sd
teacher = None
if a.teacher_frac > 0:
    from bigvgan.meldataset import get_mel_spectrogram
    h = AttrDict(json.load(open(f"{P}/hf_nvidia__bigvgan_v2_22khz_80band_256x/config.json"))) if a.no_d else h
    teacher = bigvgan.BigVGAN(h, use_cuda_kernel=False); teacher.load_state_dict(torch.load(f"{P}/hf_nvidia__bigvgan_v2_22khz_80band_256x/bigvgan_generator.pt", map_location="cpu", weights_only=False)["generator"])
    teacher.remove_weight_norm(); teacher = teacher.to(dev).eval()
if a.init: G.load_state_dict(torch.load(a.init, map_location=dev)["G"])
if a.init_hifigan or a.prune_init:
    from hifigan_model import load_hifigan
    HG, _ = load_hifigan(f"{P}/hf_csdc-atl__hifigan-universal_v1", "cpu"); hs = HG.state_dict(); gs = G.state_dict(); new = {}
    for k, v in hs.items():
        k2 = k.replace("conv_pre", "pre").replace("conv_post", "post").replace("resblocks.", "rbs.").replace("convs1", "c1").replace("convs2", "c2")
        new[k2] = v
    w = new["pre.weight"]; new["pre.weight"] = torch.cat([w, torch.zeros(w.shape[0], 2, w.shape[2])], 1)
    if a.prune_init:
        from voc7 import prune_state; new = prune_state(new, a.c)
    miss = G.load_state_dict(new, strict=True); print("init from HiFi-GAN universal", miss, flush=True)
og = torch.optim.AdamW(G.parameters(), a.lr, betas=(0.8, 0.99))
od = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), a.lr_d, betas=(0.8, 0.99)) if mpd is not None else None
lrf = lambda s: min(1, (s + 1) / 500) * (0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)) * 0.95 + 0.05)
step = 0
if os.path.exists(CK) and not a.bench:
    c = torch.load(CK, map_location=dev, weights_only=False); G.load_state_dict(c["G"]); og.load_state_dict(c["og"]); step = c["step"]
    if mpd is not None: mpd.load_state_dict(c["mpd"]); mrd.load_state_dict(c["mrd"]); od.load_state_dict(c["od"])
    print("resumed at", step, flush=True)
rng = np.random.default_rng(1000 + step)
def setlr(s):
    for o, base in ((og, a.lr), (od, a.lr_d)):
        if o is not None:
            for g in o.param_groups: g["lr"] = base * lrf(s)
def save():
    c = {"G": G.state_dict(), "og": og.state_dict(), "step": step, "c": "bigbase", "args": vars(a)}
    if mpd is not None: c.update(mpd=mpd.state_dict(), mrd=mrd.state_dict(), od=od.state_dict())
    torch.save(c, CK + ".tmp"); os.replace(CK + ".tmp", CK)
def kern(sig):
    r = int(math.ceil(3 * sig)) + 1; x = torch.arange(-r, r + 1, device=dev).float(); k = torch.exp(-0.5 * (x / max(sig, 1e-3)) ** 2); return (k / k.sum()), r
def blur(mel):
    out = mel.clone()
    for i in range(mel.shape[0]):
        if rng.random() >= a.blur_p: continue
        m = mel[i:i + 1]; st, sf_, sh = rng.uniform(0.0, 1.0), rng.uniform(0.0, 1.5), rng.uniform(0.75, 1.0)
        if st > 0.15: k, r = kern(st); m = F.conv1d(F.pad(m, (r, r), mode="replicate"), k.view(1, 1, -1).expand(80, 1, -1), groups=80)
        if sf_ > 0.15: k, r = kern(sf_); m = F.conv1d(F.pad(m.transpose(1, 2), (r, r), mode="replicate"), k.view(1, 1, -1).expand(m.shape[2], 1, -1), groups=m.shape[2]).transpose(1, 2)
        mu = m.mean(2, keepdim=True); out[i:i + 1] = mu + sh * (m - mu)
    return out
def fm_loss(fr, fg): return sum(sum(F.l1_loss(g.float(), r.detach().float()) for r, g in zip(a_, b_)) for a_, b_ in zip(fr, fg)) / sum(len(x) for x in fr)
t0 = time.time(); nb = 0
while step < a.steps:
    segs, f0s, ex = batch()
    if len(segs) < 4: continue
    y = torch.tensor(np.stack(segs)).to(dev); f0 = torch.tensor(np.stack(f0s)).to(dev)
    with torch.no_grad():
        mel = mfe(y)                                                       # (B,80,NS)
        for i, m in enumerate(ex):
            if m is not None: mel[i] = torch.tensor(m).to(dev)             # predicted mel from the acoustic model (target wave = teacher output)
        if teacher is not None and a.teacher_frac > 0:
            nt = max(1, int(round(a.teacher_frac * len(segs)))); sel = [i for i in range(len(segs)) if ex[i] is None][:nt]
            if sel:
                with torch.autocast("cuda", dtype=torch.bfloat16): w = teacher(mel[sel]).float()[:, 0]
                y[sel] = fit_ = w[:, :a.seg] if w.shape[1] >= a.seg else F.pad(w, (0, a.seg - w.shape[1]))
    setlr(step)
    with torch.no_grad(): mel_in = blur(mel) if a.blur_p > 0 else mel
    with torch.autocast("cuda", dtype=torch.bfloat16): yh = G(mel_in, f0)
    yh = yh.float()[:, :a.seg]
    if yh.shape[1] < a.seg: yh = F.pad(yh, (0, a.seg - yh.shape[1]))
    if mpd is not None and step % a.d_every == 0:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            r1, g1, _, _ = mpd(y[:, None], yh.detach()[:, None]); r2, g2, _, _ = mrd(y[:, None], yh.detach()[:, None])
            ld = sum(((1 - r.float()) ** 2).mean() + (g.float() ** 2).mean() for r, g in zip(r1 + r2, g1 + g2)) / (len(r1) + len(r2))
        od.zero_grad(); ld.backward(); torch.nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(mrd.parameters()), 500.0); od.step()
    lm = F.l1_loss(mfe(yh), mel); ls = mr_stft(yh, y); loss = 45 * lm + 5 * ls
    if mpd is not None:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            r1, g1, fr1, fg1 = mpd(y[:, None], yh[:, None]); r2, g2, fr2, fg2 = mrd(y[:, None], yh[:, None])
            lg = sum(((1 - g.float()) ** 2).mean() for g in g1 + g2) / (len(g1) + len(g2)); lfm = fm_loss(fr1, fg1) + fm_loss(fr2, fg2)
        loss = loss + lg + 2 * lfm * 3   # FM scaled like BigVGAN (lambda_fm 2 on summed layers; here layer-averaged so x3)
    og.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(G.parameters(), 5.0); og.step(); step += 1; nb += 1
    if step % 100 == 0 or a.bench:
        print(f"step {step} mel {lm.item():.3f} stft {ls.item():.3f}" + (f" D {ld.item() if step % a.d_every == 0 else float('nan'):.3f} G {lg.item():.3f} fm {lfm.item():.3f}" if mpd is not None else "") + f" {time.time()-t0:.0f}s {(time.time()-t0)/nb:.2f}s/step", flush=True)
    if a.bench and nb >= a.bench: break
    if step % a.save_every == 0 or step == a.steps: save()
if not a.bench: save(); print("done", step, flush=True)

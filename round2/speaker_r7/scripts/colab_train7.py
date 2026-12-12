"""Round 7 student-vocoder trainer for a fresh Colab runtime (each colab_execute call starts a clean VM). Chunked + restartable:
 drive_fetch: r7/t.py -> /content/t.py, r7/data.npz-parts (prepared speech), r7/ck_<NAME>.pt (previous checkpoint, if any), r7/pack.zip
 code: P=dict(NAME=..,C=..,STEPS=..,SECS=..); exec(open('/content/t.py').read())
 drive_save: /content/ck_<NAME>.pt -> r7/ck_<NAME>.pt  (after the chunk; also log)
Public-safe data only: LibriTTS dev-clean (CC BY 4.0, downloaded here) + pack.zip (web-harvest samples, Chaski, model outputs; NO ReadingCraft, NO human-teacher clips).
Init: pruned copy of speechbrain/tts-hifigan-libritts-22050Hz (Apache-2.0, HiFi-GAN V1 layout). Discriminators: pretrained BigVGAN v2 (MIT). Same losses as speaker_r7/scripts/train_voc7.py."""
import os, sys, time, math, json, glob, subprocess, zipfile
P = globals().get("P", {}); NAME = P["NAME"]; C = P["C"]; STEPS = P["STEPS"]; SECS = P.get("SECS", 2400); BS = P.get("BS", 16); SEG = P.get("SEG", 4096); PRUNE = P.get("PRUNE", True)
W = "/content/r7"; os.makedirs(W, exist_ok=True); CK = f"/content/ck_{NAME}.pt"
def sh(c): return subprocess.run(c, shell=True, capture_output=True, text=True).stdout[-600:]
if not os.path.exists(f"{W}/setup.done"):
    print(sh("pip -q install praat-parselmouth soundfile librosa nnAudio matplotlib 2>&1 | tail -1; pip -q install --no-deps bigvgan==2.4.1 2>&1 | tail -1"))
    open(f"{W}/setup.done", "w").write("1")
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, soundfile as sf, librosa
from huggingface_hub import hf_hub_download, snapshot_download
dev = "cuda"; SR, HOP, NMEL = 22050, 256, 80
# ---------------------------------------------------------------- model (same as voc7.py)
def gp(k, d): return (k * d - d) // 2
class RB1(nn.Module):
    def __init__(s, ch, k, dil):
        super().__init__(); s.c1 = nn.ModuleList([nn.Conv1d(ch, ch, k, 1, dilation=d, padding=gp(k, d)) for d in dil]); s.c2 = nn.ModuleList([nn.Conv1d(ch, ch, k, 1, padding=gp(k, 1)) for _ in dil])
    def forward(s, x):
        for a, b in zip(s.c1, s.c2): x = b(F.leaky_relu(a(F.leaky_relu(x, 0.1)), 0.1)) + x
        return x
class GenS(nn.Module):
    def __init__(s, c=248, nin=82, rates=(8, 8, 2, 2), ks=(16, 16, 4, 4), rk=(3, 7, 11), rd=((1, 3, 5),) * 3):
        super().__init__(); s.c, s.nin, s.rates = c, nin, rates; s.pre = nn.Conv1d(nin, c, 7, 1, padding=3)
        s.ups = nn.ModuleList([nn.ConvTranspose1d(c // 2 ** i, c // 2 ** (i + 1), k, u, padding=(k - u) // 2) for i, (u, k) in enumerate(zip(rates, ks))])
        s.rbs = nn.ModuleList([RB1(c // 2 ** (i + 1), k, d) for i in range(len(rates)) for k, d in zip(rk, rd)]); s.nk = len(rk); s.post = nn.Conv1d(c // 2 ** len(rates), 1, 7, 1, padding=3)
    def forward(s, mel, f0=None):
        x = s.pre(torch.cat([mel, f0], 1) if f0 is not None else mel)
        for i, up in enumerate(s.ups):
            x = up(F.leaky_relu(x, 0.1)); xs = 0
            for j in range(s.nk): xs = xs + s.rbs[i * s.nk + j](x)
            x = xs / s.nk
        return torch.tanh(s.post(F.leaky_relu(x)))[:, 0]
def prune_state(sd, c, rates=(8, 8, 2, 2)):
    n = len(rates); nk = 3; Wn = [c // 2 ** s for s in range(n + 1)]; keep = []
    for s in range(n + 1):
        if s == 0: imp = sd["pre.weight"].abs().sum((1, 2)) + sd["ups.0.weight"].abs().sum((1, 2))
        else:
            imp = sd[f"ups.{s-1}.weight"].abs().sum((0, 2))
            for j in range(nk):
                for d in range(3): imp = imp + sd[f"rbs.{(s-1)*nk+j}.c2.{d}.weight"].abs().sum((1, 2))
            imp = imp + (sd[f"ups.{s}.weight"].abs().sum((1, 2)) if s < n else sd["post.weight"].abs().sum((0, 2)))
        keep.append(torch.sort(torch.topk(imp, Wn[s]).indices).values)
    o = {"pre.weight": sd["pre.weight"][keep[0]], "pre.bias": sd["pre.bias"][keep[0]]}
    for i in range(n):
        o[f"ups.{i}.weight"] = sd[f"ups.{i}.weight"][keep[i]][:, keep[i + 1]]; o[f"ups.{i}.bias"] = sd[f"ups.{i}.bias"][keep[i + 1]]
        for j in range(nk):
            for cc in ("c1", "c2"):
                for d in range(3): k = f"rbs.{i*nk+j}.{cc}.{d}"; o[k + ".weight"] = sd[k + ".weight"][keep[i + 1]][:, keep[i + 1]]; o[k + ".bias"] = sd[k + ".bias"][keep[i + 1]]
    o["post.weight"] = sd["post.weight"][:, keep[n]]; o["post.bias"] = sd["post.bias"]; return o
def sb_state():
    d = snapshot_download("speechbrain/tts-hifigan-libritts-22050Hz", local_dir="/content/sbhifi"); sd = torch.load(f"{d}/generator.ckpt", map_location="cpu"); out = {}
    for k in sd:
        if k.endswith("weight_g"):
            b = k[:-len("weight_g")]; g, v = sd[k], sd[b + "weight_v"]; nrm = v.flatten(1).norm(dim=1).view(-1, *([1] * (v.dim() - 1))); w = v * (g / nrm)
            nk = b.replace(".conv.", ".").replace("conv_pre", "pre").replace("conv_post", "post").replace("resblocks.", "rbs.").replace("convs1", "c1").replace("convs2", "c2"); out[nk + "weight"] = w
        elif k.endswith(".bias"): out[k.replace(".conv.", ".").replace("conv_pre", "pre").replace("conv_post", "post").replace("resblocks.", "rbs.").replace("convs1", "c1").replace("convs2", "c2")] = sd[k]
    w = out["pre.weight"]; out["pre.weight"] = torch.cat([w, torch.zeros(w.shape[0], 2, w.shape[2])], 1); return out
# ---------------------------------------------------------------- mel + losses
FB = torch.tensor(librosa.filters.mel(sr=SR, n_fft=1024, n_mels=NMEL, fmin=0, fmax=11025), dtype=torch.float32, device=dev); WIN = torch.hann_window(1024, device=dev)
def mel_of(y):
    S = torch.stft(y, 1024, HOP, 1024, WIN, center=True, pad_mode="reflect", return_complex=True); return torch.log(torch.clamp(FB @ (S.real ** 2 + S.imag ** 2 + 1e-9).sqrt(), min=1e-5))
def mr_stft(a, b, sizes=(256, 512, 1024, 2048)):
    t = 0
    for n in sizes:
        w = torch.hann_window(n, device=a.device); A = torch.stft(a, n, n // 4, n, w, return_complex=True).abs(); B = torch.stft(b, n, n // 4, n, w, return_complex=True).abs()
        t = t + (A - B).norm() / (B.norm() + 1e-7) + (torch.log(A + 1e-5) - torch.log(B + 1e-5)).abs().mean()
    return t / len(sizes)
def f0_of(y, nf):
    import parselmouth
    out = np.zeros((2, nf), np.float32)
    try:
        p = parselmouth.Sound(np.asarray(y, np.float64), SR).to_pitch_ac(time_step=HOP / SR, pitch_floor=60, pitch_ceiling=600); f = np.array([p.get_value_at_time(i * HOP / SR) for i in range(nf)]); v = np.isfinite(f) & (f > 0)
        out[0, v] = (np.log(f[v]) - math.log(150.0)) / 0.5; out[1, v] = 1
    except Exception: pass
    return out
# ---------------------------------------------------------------- data (cached in /content/r7/data.npz; fetched from Drive after the first chunk)
if not os.path.exists(f"{W}/data.npz"):
    t0 = time.time(); print(sh("cd /content && wget -q https://www.openslr.org/resources/60/dev-clean.tar.gz && tar xzf dev-clean.tar.gz && echo got"))
    wavs = sorted(glob.glob("/content/LibriTTS/dev-clean/*/*/*.wav")); rng0 = np.random.default_rng(0); rng0.shuffle(wavs); segs, f0s, off, foff = [], [], [0], [0]; tot = 0
    for p in wavs:
        y, sr = sf.read(p, dtype="float32"); y = librosa.resample(y, orig_sr=sr, target_sr=SR); y = y[: len(y) // HOP * HOP]
        if len(y) < 3 * SEG: continue
        nf = 1 + len(y) // HOP; segs.append((y * 32767).astype(np.int16)); f0s.append(f0_of(y, nf)); tot += len(y); off.append(tot); foff.append(foff[-1] + nf)
        if tot > 3.0 * 3600 * SR: break
    ours = []
    if os.path.exists("/content/pack.zip"):
        zipfile.ZipFile("/content/pack.zip").extractall("/content/pk")
        for p in glob.glob("/content/pk/pack/*/*.wav"):
            y, sr = sf.read(p, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y; y = librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y; y = np.pad(y, (0, (-len(y)) % HOP)); ours.append((y, f0_of(y, 1 + len(y) // HOP)))
    np.savez(f"{W}/data.npz", pcm=np.concatenate(segs), off=np.array(off), f0=np.concatenate(f0s, 1), foff=np.array(foff), ours_n=len(ours), **{f"oy{i}": o[0] for i, o in enumerate(ours)}, **{f"of{i}": o[1] for i, o in enumerate(ours)})
    print("data built", tot / SR / 3600, "h libri,", len(ours), "own clips", time.time() - t0)
Z = np.load(f"{W}/data.npz"); pcm, off, lf0, foff = Z["pcm"], Z["off"], Z["f0"], Z["foff"]; ours = [(Z[f"oy{i}"], Z[f"of{i}"]) for i in range(int(Z["ours_n"]))]
NS = SEG // HOP + 1
# ---------------------------------------------------------------- models
G = GenS(C).to(dev); step = 0
sys.path.insert(0, ""); import bigvgan; from bigvgan.env import AttrDict
from bigvgan.discriminators import MultiPeriodDiscriminator, MultiScaleSubbandCQTDiscriminator
cfgp = hf_hub_download("nvidia/bigvgan_v2_22khz_80band_256x", "config.json"); h = AttrDict(json.load(open(cfgp))); mpd = MultiPeriodDiscriminator(h).to(dev); mrd = MultiScaleSubbandCQTDiscriminator(h).to(dev)
og = torch.optim.AdamW(G.parameters(), P.get("LR", 1e-4), betas=(0.8, 0.99)); od = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), 1e-4, betas=(0.8, 0.99))
if os.path.exists(CK):
    c = torch.load(CK, map_location=dev, weights_only=False); G.load_state_dict(c["G"]); og.load_state_dict(c["og"]); step = c["step"]; mpd.load_state_dict(c["mpd"]); mrd.load_state_dict(c["mrd"]); od.load_state_dict(c["od"]); print("resumed", step)
else:
    sd = torch.load(hf_hub_download("nvidia/bigvgan_v2_22khz_80band_256x", "bigvgan_discriminator_optimizer.pt"), map_location="cpu", weights_only=False); mpd.load_state_dict(sd["mpd"]); mrd.load_state_dict(sd["mrd"]); del sd
    st = sb_state(); st = prune_state(st, C) if C < 512 else st; print("init", G.load_state_dict(st))
rng = np.random.default_rng(1000 + step)
def kern(sig):
    r = int(math.ceil(3 * sig)) + 1; x = torch.arange(-r, r + 1, device=dev).float(); k = torch.exp(-0.5 * (x / max(sig, 1e-3)) ** 2); return k / k.sum(), r
def blur(mel, p=0.5):
    out = mel.clone()
    for i in range(mel.shape[0]):
        if rng.random() >= p: continue
        m = mel[i:i + 1]; st, sf_, sh_ = rng.uniform(0, 1.0), rng.uniform(0, 1.5), rng.uniform(0.75, 1.0)
        if st > 0.15: k, r = kern(st); m = F.conv1d(F.pad(m, (r, r), mode="replicate"), k.view(1, 1, -1).expand(80, 1, -1), groups=80)
        if sf_ > 0.15: k, r = kern(sf_); m = F.conv1d(F.pad(m.transpose(1, 2), (r, r), mode="replicate"), k.view(1, 1, -1).expand(m.shape[2], 1, -1), groups=m.shape[2]).transpose(1, 2)
        mu = m.mean(2, keepdim=True); out[i:i + 1] = mu + sh_ * (m - mu)
    return out
def batch():
    segs, f0s = [], []
    while len(segs) < BS:
        if ours and rng.random() < 0.15:
            y, f = ours[rng.integers(len(ours))]
            if len(y) >= SEG: k = rng.integers((len(y) - SEG) // HOP + 1); s, ff = y[k * HOP:k * HOP + SEG], f[:, k:k + NS]
            else:
                j = rng.integers(0, (SEG - len(y)) // HOP + 1); s = np.zeros(SEG, np.float32); s[j * HOP:j * HOP + len(y)] = y; ff = np.zeros((2, NS), np.float32); n = min(f.shape[1], NS - j); ff[:, j:j + n] = f[:, :n]
        else:
            i = rng.integers(len(off) - 1); n = off[i + 1] - off[i]; k = rng.integers((n - SEG) // HOP + 1); o = off[i] + k * HOP; s = pcm[o:o + SEG].astype(np.float32) / 32768; ff = lf0[:, foff[i] + k: foff[i] + k + NS]
        if ff.shape[1] < NS or len(s) < SEG: continue
        segs.append(s * 10 ** (rng.uniform(-8, 3) / 20)); f0s.append(ff)
    return torch.tensor(np.stack(segs)).to(dev), torch.tensor(np.stack(f0s)).to(dev)
lrf = lambda s: min(1, (s + 1) / 300) * (0.5 * (1 + math.cos(math.pi * min(s, STEPS) / STEPS)) * 0.95 + 0.05)
def fm(fr, fg): return sum(sum(F.l1_loss(g.float(), r.detach().float()) for r, g in zip(a, b)) for a, b in zip(fr, fg)) / sum(len(x) for x in fr)
def save():
    torch.save({"G": G.state_dict(), "og": og.state_dict(), "step": step, "c": C, "mpd": mpd.state_dict(), "mrd": mrd.state_dict(), "od": od.state_dict()}, CK + ".tmp"); os.replace(CK + ".tmp", CK)
t0 = time.time(); log = []
while step < STEPS and time.time() - t0 < SECS:
    y, f0 = batch()
    for o_, b_ in ((og, 1e-4), (od, 1e-4)):
        for g in o_.param_groups: g["lr"] = P.get("LR", 1e-4) * lrf(step) if o_ is og else 1e-4 * lrf(step)
    with torch.no_grad(): mel = mel_of(y); mi = blur(mel)
    with torch.autocast("cuda", dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16): yh = G(mi, f0)
    yh = yh.float()[:, :SEG]
    if step % 2 == 0:
        with torch.autocast("cuda", dtype=torch.float16):
            r1, g1, _, _ = mpd(y[:, None], yh.detach()[:, None]); r2, g2, _, _ = mrd(y[:, None], yh.detach()[:, None]); ld = sum(((1 - r.float()) ** 2).mean() + (g.float() ** 2).mean() for r, g in zip(r1 + r2, g1 + g2)) / (len(r1) + len(r2))
        od.zero_grad(); ld.backward(); torch.nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(mrd.parameters()), 500.0); od.step()
    lm = F.l1_loss(mel_of(yh), mel); ls = mr_stft(yh, y)
    with torch.autocast("cuda", dtype=torch.float16):
        r1, g1, fr1, fg1 = mpd(y[:, None], yh[:, None]); r2, g2, fr2, fg2 = mrd(y[:, None], yh[:, None]); lg = sum(((1 - g.float()) ** 2).mean() for g in g1 + g2) / (len(g1) + len(g2)); lfm = fm(fr1, fg1) + fm(fr2, fg2)
    loss = 45 * lm + 5 * ls + lg + 6 * lfm; og.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(G.parameters(), 5.0); og.step(); step += 1
    if step % 100 == 0: print(f"step {step} mel {lm.item():.3f} stft {ls.item():.3f} fm {lfm.item():.3f} {time.time()-t0:.0f}s", flush=True)
    if step % 500 == 0: save()
save(); print("chunk done at step", step, "of", STEPS, "size MB", os.path.getsize(CK) / 1e6)

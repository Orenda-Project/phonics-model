"""ROUND 9 acoustic + BigVGAN-base joint trainer (native 8 kHz-fmax mel, 80 mel + 2 pitch channels). Derived from train_ac8.py. Changes: mel = MelFE8; vocoder = bigb9.BigB (14 M) with its MPD/CQT discriminators from the vocoder checkpoint; the waveform path uses --nwav items cropped to --wseg frames (BigVGAN base is ~10x heavier than the student); --focus/--focus_boost oversample the always-wrong sounds; --drop_bad removes training targets the audit found inconsistent with the references (audit_targets9.py); --webval adds real focus-sound clips from the listener web test set (jbdowse, readnaturally).
Original doc: Round 8 acoustic-model trainer (spark .venv-a). Derived from round 6 train_ac6.py. One file for the three round 8 candidates:
  a) mel GAN:   --init ck/ac_v5c.pt --gan_w 1 (multi-scale patch discriminator on 80-mel windows + feature matching), acoustic model alone.
  b) bigger:    --D 256 --I 512 --dils 1,2,4,1,2,4,1,2,4,1,2,4 (from scratch) with the same GAN loss.
  c) joint:     --joint ck/p352.pt : acoustic model + student vocoder trained end to end, waveform losses (mel L1, MR-STFT, BigVGAN MPD + CQT discriminators, feature matching) flow back into the acoustic model.
Restartable: re-running the same command resumes ck/NAME.pt (every --save_every steps, tmp+rename); a lite copy (acoustic + G only) is also written at the steps in --keep_at as ck/NAME_s<step>.pt.
--public drops every clip whose source collection is readingcraft or human_teacher (also their voice-converted copies): the result is not trained on that audio (use it with no --init from a model that saw it).
Run: nice -n 10 python -I train_ac8.py --name X ... > logs/X.log 2>&1 &   (one training at a time on spark, --workers is not needed: no DataLoader)"""
import argparse, pickle, time, json, math, os, sys, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
R = os.path.expanduser("~/kamal/phonics-model"); D2 = f"{R}/round2"; H8 = f"{D2}/speaker_r9"; H8o = f"{D2}/speaker_r8"; ST = f"{D2}/speaker_tiny"; P = f"{D2}/speaker_r7/pretrained"
sys.path.insert(0, ST); sys.path.insert(0, f"{H8}/scripts"); sys.path.insert(0, f"{P}/pylib_bigvgan"); sys.path.append(f"{D2}/speaker_r4/pylib_mpl"); sys.path.append(f"{P}/pylib_nnaudio")
from common import *; from acoustic import Acoustic; from vocf0 import f0_track; from mel8 import MelFE8; import bigb9
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--stretch", type=float, default=0.7); ap.add_argument("--edge_w", type=float, default=3.0); ap.add_argument("--stop_w", type=float, default=4.0); ap.add_argument("--stop_boost", type=float, default=2.0); ap.add_argument("--stop_hold", type=int, default=8)
ap.add_argument("--delta_w", type=float, default=1.0); ap.add_argument("--D", type=int, default=128); ap.add_argument("--I", type=int, default=256); ap.add_argument("--dils", default="1,2,4,1,2,4")
ap.add_argument("--data", default="data/items8.pkl"); ap.add_argument("--f0smooth", type=int, default=15); ap.add_argument("--init", default=""); ap.add_argument("--wd", type=float, default=0.01); ap.add_argument("--public", action="store_true")
ap.add_argument("--gan_w", type=float, default=0.0); ap.add_argument("--fm_w", type=float, default=2.0); ap.add_argument("--gan_start", type=int, default=0); ap.add_argument("--gv_w", type=float, default=0.0)
ap.add_argument("--joint", default="", help="student vocoder checkpoint (ck/p352.pt: G, mpd, mrd) to train jointly"); ap.add_argument("--lr_g", type=float, default=5e-5); ap.add_argument("--lr_d", type=float, default=5e-5)
ap.add_argument("--ac_w", type=float, default=20.0, help="weight of the acoustic mel/f0 loss inside the joint loss"); ap.add_argument("--jit", type=float, default=20.0, help="pitch jitter (cents, white, per frame) added to the F0 fed to the vocoder in joint training, like synthesis")
ap.add_argument("--wav_stretch", type=float, default=0.2, help="in joint mode the stretch share is lower so more items reach the waveform losses"); ap.add_argument("--seg", type=int, default=16, help="frames in the discriminator window (waveform)")
ap.add_argument("--anchor", type=float, default=0.3, help="joint: share of the waveform-loss items that feed the vocoder the TRUE mel and F0 of the clip instead of the predicted ones (keeps it a good copy-synthesis vocoder)"); ap.add_argument("--g_start", type=int, default=0, help="joint: steps of acoustic-only training before the waveform path starts (for from-scratch acoustic models)"); ap.add_argument("--kaggle", action="store_true", help="add the 39 Kaggle phoneme-collection clips (real, owner-approved; GPL-3.0 origin unknown: INTERNAL UNTIL LICENCE CHECKED)"); ap.add_argument("--save_every", type=int, default=500); ap.add_argument("--keep_at", default=""); ap.add_argument("--bench", type=int, default=0); ap.add_argument("--nwav", type=int, default=8); ap.add_argument("--wseg", type=int, default=32); ap.add_argument("--focus", default=""); ap.add_argument("--focus_boost", type=float, default=3.0); ap.add_argument("--drop_bad", action="store_true"); ap.add_argument("--webval", action="store_true"); ap.add_argument("--internal_extra", action="store_true", help="add the Kaggle clips (INTERNAL)"); ap.add_argument("--no_d", action="store_true")
a = ap.parse_args(); dev = "cuda"; torch.manual_seed(a.seed); torch.backends.cudnn.benchmark = False
DILS = tuple(int(x) for x in a.dils.split(","))
CK = f"{H8}/ck/{a.name}.pt"; J = bool(a.joint)
d = pickle.load(open(f"{ST}/{a.data}", "rb")); items, sids, voices, methods = d["items"], d["sids"], d["voices"], d["methods"]
SID = {s: i for i, s in enumerate(sids)}; VID = {v: i for i, v in enumerate(voices)}; MID = {m: i for i, m in enumerate(methods)}
mfe = MelFE8().to(dev)
BAD = {"readingcraft", "human_teacher"}
tr = [i for i in items if i["split"] == "train" and not (a.public and i["coll"] in BAD)]
BADT = {("web_wikimedia", "digraph-th-quiet"), ("web_polyu", "digraph-zh"), ("web_polyu", "cons-v")}   # audit: voiced "quiet th" (refs are voiceless, 50-80% hiss), 1.8 s fully voiced "zh" with no hiss, "v" with 15% above 6 kHz (res/audit_targets9.md)
if a.drop_bad: n0 = len(tr); tr = [i for i in tr if (i["coll"], i["sid"]) not in BADT]; print("drop_bad removed", n0 - len(tr), flush=True)
if a.kaggle or a.internal_extra:
    assert not a.public
    tr += pickle.load(open(f"{H8o}/ck/items_kaggle.pkl", "rb"))
if a.webval: wv = pickle.load(open(f"{H8}/ck/items_webval9.pkl", "rb")); tr += wv; print("webval items", len(wv), flush=True)
cp = f"{H8}/ck/cache9_mel8_{os.path.basename(a.data)}_{a.f0smooth}.pt"; cache = torch.load(cp, weights_only=False) if os.path.exists(cp) else {}
for it in tr:
    it["wavp"] = pad256(it["wav"])
    if it["id"] in cache: it["mel"] = cache[it["id"]]; continue
    y = torch.tensor(it["wavp"])[None].to(dev); m = mfe(y)[0].cpu(); ft = f0_track(it["wavp"], m.shape[1])
    if a.f0smooth:
        k = a.f0smooth | 1; v = ft[1]; num = F.avg_pool1d((ft[0] * v)[None, None], k, 1, k // 2, count_include_pad=False)[0, 0]; den = F.avg_pool1d(v[None, None], k, 1, k // 2, count_include_pad=False)[0, 0]
        ft = torch.stack([num / den.clamp(min=1e-3) * v, v])
    it["mel"] = torch.cat([m, ft], 0); cache[it["id"]] = it["mel"]
if not os.path.exists(cp): torch.save(cache, cp)
MU, SD = -4.5, 2.5
cnt = {}; [cnt.__setitem__(i["sid"], cnt.get(i["sid"], 0) + 1) for i in tr]
GLS = {"oi-oy", "ow-ou", "long-a", "long-i", "long-o", "r-ear", "r-air", "r-ure", "aw-au", "r-or"}; STP = {"stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"}
FOC = {x for x in a.focus.split(",") if x}
w = np.array([1 / np.sqrt(cnt[i["sid"]]) * (a.stop_boost if i["sid"] in STP else 1.0) * (a.focus_boost if i["sid"] in FOC else 1.0) for i in tr]); w /= w.sum()
print("per-collection counts (real/converted):", {f"{c}/{k}": sum(1 for i in tr if i["coll"] == c and i["kind"] == k) for c in sorted({i["coll"] for i in tr}) for k in ("real", "converted") if any(i["coll"] == c and i["kind"] == k for i in tr)}, flush=True)
print("focus share of draws", round(float(sum(w[j] for j, i in enumerate(tr) if i["sid"] in FOC)), 3), flush=True)
print("train items", len(tr), "public-only" if a.public else "all collections", "colls", sorted({i["coll"] for i in tr}), flush=True)
model = Acoustic(len(sids), len(voices), len(methods), a.D, a.I, dils=DILS, f0=True, glide=True).to(dev); print("acoustic params", count(model), flush=True)
if a.init:
    ck0 = torch.load(a.init if a.init.startswith("/") else f"{H8}/{a.init}", map_location=dev, weights_only=False); assert ck0["sids"] == sids and ck0["voices"] == voices and ck0["methods"] == methods
    model.load_state_dict(ck0["model"]); print("init acoustic from", a.init, flush=True)
oa = torch.optim.AdamW(model.parameters(), a.lr, betas=(0.9, 0.98), weight_decay=a.wd)
class PD(nn.Module):
    def __init__(s):
        super().__init__(); ch = [1, 16, 32, 64, 64]
        s.cs = nn.ModuleList([nn.utils.parametrizations.spectral_norm(nn.Conv2d(ch[i], ch[i + 1], 3, (2, 1) if i < 3 else 1, 1)) for i in range(4)]); s.out = nn.Conv2d(64, 1, 3, 1, 1)
    def forward(s, x):
        fs = []
        for c in s.cs: x = F.leaky_relu(c(x), 0.2); fs.append(x)
        return s.out(x), fs
class MSD(nn.Module):   # multi-scale: full resolution, and the mel average-pooled 2x in time and frequency
    def __init__(s): super().__init__(); s.d = nn.ModuleList([PD(), PD()])
    def forward(s, x):
        o1, f1 = s.d[0](x); o2, f2 = s.d[1](F.avg_pool2d(x, 2)); return [o1, o2], f1 + f2
Dm = None
if a.gan_w > 0: Dm = MSD().to(dev); odm = torch.optim.AdamW(Dm.parameters(), a.lr * 0.5, betas=(0.5, 0.9))
G = mpd = mrd = None
if J:
    vc = torch.load(a.joint if a.joint.startswith("/") else f"{H8}/{a.joint}", map_location=dev, weights_only=False); assert vc["c"] == "bigbase" and vc.get("mel") == "mel8"
    G = bigb9.BigB("mel8").to(dev); G.load_state_dict(vc["G"]); print("joint: BigVGAN base from step", vc.get("step"), flush=True)
    og = torch.optim.AdamW(G.parameters(), a.lr_g, betas=(0.8, 0.99))
    if not a.no_d:
        import bigvgan; from bigvgan.env import AttrDict
        from bigvgan.discriminators import MultiPeriodDiscriminator, MultiScaleSubbandCQTDiscriminator
        h = AttrDict(json.load(open(f"{P}/hf_nvidia__bigvgan_v2_22khz_80band_256x/config.json"))); mpd = MultiPeriodDiscriminator(h).to(dev); mrd = MultiScaleSubbandCQTDiscriminator(h).to(dev)
        mpd.load_state_dict(vc["mpd"]); mrd.load_state_dict(vc["mrd"]); od = torch.optim.AdamW(list(mpd.parameters()) + list(mrd.parameters()), a.lr_d, betas=(0.8, 0.99)); od.load_state_dict(vc["od"])
    del vc
step = 0
def lrf(s): return min(1, (s + 1) / 300) * (0.5 * (1 + math.cos(math.pi * min(s, a.steps) / a.steps)) * 0.98 + 0.02)
def meta(): return {"voices": voices, "methods": methods, "sids": sids, "MU": MU, "SD": SD, "D": a.D, "I": a.I, "dils": DILS, "f0": True, "glide": True, "args": vars(a), "step": step}
def save(path=None, lite=False):
    c = {"model": model.state_dict(), **meta()}
    if J: c.update(G=G.state_dict(), c=G.c, mel="mel8")
    if not lite:
        c["oa"] = oa.state_dict()
        if Dm is not None: c.update(Dm=Dm.state_dict(), odm=odm.state_dict())
        if J: c["og"] = og.state_dict()
        if J and mpd is not None: c.update(mpd=mpd.state_dict(), mrd=mrd.state_dict(), od=od.state_dict())
    p = path or CK; torch.save(c, p + ".tmp"); os.replace(p + ".tmp", p)
if os.path.exists(CK) and not a.bench:
    c = torch.load(CK, map_location=dev, weights_only=False); model.load_state_dict(c["model"]); oa.load_state_dict(c["oa"]); step = c["step"]
    if Dm is not None: Dm.load_state_dict(c["Dm"]); odm.load_state_dict(c["odm"])
    if J:
        G.load_state_dict(c["G"]); og.load_state_dict(c["og"])
        if mpd is not None: mpd.load_state_dict(c["mpd"]); mrd.load_state_dict(c["mrd"]); od.load_state_dict(c["od"])
    print("RESUMED at step", step, flush=True)
rng = np.random.default_rng(a.seed * 100003 + step)
KEEP = {int(x) for x in a.keep_at.split(",") if x}
def stretch(mel, f, hold=4):
    Fn = mel.shape[1]; h, t = min(hold, Fn // 4), min(6, Fn // 4); nn_ = max(2, int(round(Fn * f))) - h - t; mid = mel[:, h:Fn - t]
    if mid.shape[1] < 2 or nn_ < 2: return mel
    mid = F.interpolate(mid[None], size=nn_, mode="linear", align_corners=True)[0]; return torch.cat([mel[:, :h], mid, mel[:, Fn - t:]], 1)
def fm_loss(fr, fg): return sum(sum(F.l1_loss(g.float(), r.detach().float()) for r, g in zip(a_, b_)) for a_, b_ in zip(fr, fg)) / sum(len(x) for x in fr)
pst = a.wav_stretch if J else a.stretch; t0 = time.time(); nb = 0; STRIDE = HOP
while step < a.steps:
    idx = rng.choice(len(tr), a.bs, p=w)
    mels, sidl, vl, ml, nl, plain, stpl = [], [], [], [], [], [], []
    for j in idx:
        it = tr[j]; m = it["mel"]; st = False
        if rng.random() < pst and m.shape[1] >= 8: m = stretch(m, float(np.exp(rng.uniform(np.log(0.6), np.log(1.7)))), a.stop_hold if it["sid"] in STP else 4); st = True
        mels.append(m); nl.append(m.shape[1]); sidl.append(SID[it["sid"]]); vl.append(VID[it["voice"]]); ml.append(MID[it["method"]]); plain.append(not st); stpl.append(it["sid"] in STP)
    Fm = max(nl); M = torch.zeros(a.bs, NMEL + 2, Fm)
    for b, m in enumerate(mels): M[b, :, :m.shape[1]] = m
    M = M.to(dev); nfr = torch.tensor(nl, device=dev)[:, None]
    for g_ in oa.param_groups: g_["lr"] = a.lr * lrf(step)
    pred, valid = model(torch.tensor(sidl, device=dev)[:, None], nfr, torch.tensor(vl, device=dev), torch.tensor(ml, device=dev))
    tgt = M.clone(); tgt[:, :NMEL] = (M[:, :NMEL] - MU) / SD
    wt = valid.float().clone()
    for b, n in enumerate(nl):
        wt[b, :min(4, n)] *= a.edge_w; wt[b, max(0, n - 4):n] *= a.edge_w
        if a.stop_w > 0 and stpl[b]: wt[b, :min(10, n)] = valid[b, :min(10, n)].float() * a.stop_w
    l1 = (((pred[:, :NMEL] - tgt[:, :NMEL]).abs().mean(1)) * wt).sum() / wt.sum(); loss_ac = l1
    if a.delta_w > 0:
        dm = (wt[:, 1:] * wt[:, :-1] > 0).float(); dl = ((pred[:, :NMEL, 1:] - pred[:, :NMEL, :-1]) - (tgt[:, :NMEL, 1:] - tgt[:, :NMEL, :-1])).abs().mean(1); loss_ac = loss_ac + a.delta_w * (dl * dm).sum() / dm.sum().clamp(min=1)
    vt = (tgt[:, NMEL + 1] > 0.5).float()
    loss_ac = loss_ac + 5 * (((pred[:, NMEL] - tgt[:, NMEL]).abs() * vt * wt).sum() / (vt * wt).sum().clamp(min=1)) + 2 * (((pred[:, NMEL + 1] - tgt[:, NMEL + 1]).abs() * wt).sum() / wt.sum())
    gvl = gl = dl_ = torch.zeros(())
    if a.gv_w > 0:
        vm = valid.float()[:, None, :]; nn_ = vm.sum(2).clamp(min=2); P_ = pred[:, :NMEL]; T_ = tgt[:, :NMEL]; mp = (P_ * vm).sum(2, keepdim=True) / nn_.unsqueeze(2); mt = (T_ * vm).sum(2, keepdim=True) / nn_.unsqueeze(2)
        sp = (((P_ - mp) ** 2 * vm).sum(2) / nn_ + 1e-4).sqrt(); st_ = (((T_ - mt) ** 2 * vm).sum(2) / nn_ + 1e-4).sqrt(); gvl = (sp - st_).abs().mean(); loss_ac = loss_ac + a.gv_w * gvl
    if Dm is not None and step >= a.gan_start:
        Lw = 16; ok = [b for b, n in enumerate(nl) if n >= Lw + 2]
        if len(ok) >= 4:
            st0 = {b: int(rng.integers(0, nl[b] - Lw + 1)) for b in ok}
            fk = torch.stack([pred[b, :NMEL, st0[b]:st0[b] + Lw] for b in ok])[:, None]; rl = torch.stack([tgt[b, :NMEL, st0[b]:st0[b] + Lw] for b in ok])[:, None]
            dr, _ = Dm(rl); df, _ = Dm(fk.detach()); dl_ = sum(((x - 1) ** 2).mean() for x in dr) + sum((x ** 2).mean() for x in df); odm.zero_grad(); dl_.backward(); odm.step()
            dfk, ffk = Dm(fk); _, frl = Dm(rl); gl = sum(((x - 1) ** 2).mean() for x in dfk) + a.fm_w * sum((x - y.detach()).abs().mean() for x, y in zip(ffk, frl)); loss_ac = loss_ac + a.gan_w * gl
    lm = ls = lg = lfm = ld = torch.zeros(())
    JJ = J and step >= a.g_start
    if JJ:
        pl = [b for b in range(a.bs) if plain[b] and nl[b] >= 8]
        if len(pl) >= 2:
            pl = [pl[k] for k in rng.permutation(len(pl))[:a.nwav]]; W = a.wseg; NSg = W + 1
            pm_all = pred[pl, :NMEL] * SD + MU; vv_all = (pred[pl, NMEL + 1] > 0.5).float(); lf_all = pred[pl, NMEL] * vv_all
            if a.anchor > 0:
                am_ = torch.tensor(rng.random(len(pl)) < a.anchor, device=dev); pm_all = torch.where(am_[:, None, None], M[pl, :NMEL], pm_all); vv_all = torch.where(am_[:, None], M[pl, NMEL + 1], vv_all); lf_all = torch.where(am_[:, None], M[pl, NMEL] * M[pl, NMEL + 1], lf_all)
            if a.jit > 0: lf_all = lf_all + torch.randn_like(lf_all) * (a.jit * 0.001155) * vv_all
            mel_in = torch.full((len(pl), NMEL, NSg), -11.5, device=dev); f_in = torch.zeros(len(pl), 2, NSg, device=dev); yt = torch.zeros(len(pl), W * HOP, device=dev); vlen = []; s0 = []
            for k, b in enumerate(pl):
                n = nl[b]; st0 = int(rng.integers(0, max(1, n - W))) if n > W else 0; e = min(n, st0 + NSg); m_ = e - st0
                mel_in[k, :, :m_] = pm_all[k, :, st0:e]; f_in[k, 0, :m_] = lf_all[k, st0:e]; f_in[k, 1, :m_] = vv_all[k, st0:e]
                wv_ = tr[idx[b]]["wavp"][st0 * HOP:(st0 + W) * HOP]; yt[k, :len(wv_)] = torch.tensor(wv_, device=dev); vlen.append(min(W * HOP, max(0, (n - 1 - st0) * HOP))); s0.append(st0)
            with torch.autocast("cuda", dtype=torch.bfloat16): yh = G(mel_in, f_in)
            yh = fit(yh.float(), W * HOP); vm_ = torch.zeros(len(pl), W * HOP, device=dev)
            for k, v_ in enumerate(vlen): vm_[k, :v_] = 1
            yh = yh * vm_; ytm = yt * vm_; mh = mfe(yh); mt = mfe(ytm)
            fwm = torch.zeros(len(pl), W + 1, device=dev)
            for k, v_ in enumerate(vlen): fwm[k, :v_ // HOP + 1] = 1
            lm = ((mh - mt).abs().mean(1) * fwm).sum() / fwm.sum().clamp(min=1)
            ls = torch.stack([mr_stft(yh[k:k + 1, :vlen[k]], ytm[k:k + 1, :vlen[k]]) for k in range(len(pl)) if vlen[k] >= 2048]).mean()
            if mpd is not None:
                ok = [k for k in range(len(pl)) if vlen[k] >= 4096]
                if len(ok) >= 2:
                    L_ = min(vlen[k] for k in ok); ys = torch.stack([ytm[k, :L_] for k in ok])[:, None]; yg = torch.stack([yh[k, :L_] for k in ok])[:, None]
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        r1, g1, _, _ = mpd(ys, yg.detach()); r2, g2, _, _ = mrd(ys, yg.detach()); ld = sum(((1 - r.float()) ** 2).mean() + (g.float() ** 2).mean() for r, g in zip(r1 + r2, g1 + g2)) / (len(r1) + len(r2))
                    od.zero_grad(); ld.backward(); torch.nn.utils.clip_grad_norm_(list(mpd.parameters()) + list(mrd.parameters()), 500.0); od.step()
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        r1, g1, fr1, fg1 = mpd(ys, yg); r2, g2, fr2, fg2 = mrd(ys, yg); lg = sum(((1 - g.float()) ** 2).mean() for g in g1 + g2) / (len(g1) + len(g2)); lfm = fm_loss(fr1, fg1) + fm_loss(fr2, fg2)
    loss = a.ac_w * loss_ac if JJ else loss_ac
    if JJ: loss = loss + 45 * lm + 5 * ls + lg + 6 * lfm
    oa.zero_grad(); 
    if JJ:
        for g_ in og.param_groups: g_["lr"] = a.lr_g * lrf(step)
        if mpd is not None:
            for g_ in od.param_groups: g_["lr"] = a.lr_d * lrf(step)
        og.zero_grad()
    loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); oa.step()
    if JJ: torch.nn.utils.clip_grad_norm_(G.parameters(), 5.0); og.step()
    step += 1; nb += 1
    if step % 100 == 0 or a.bench: print(f"step {step} ac {float(l1):.4f} loss_ac {float(loss_ac):.3f} gv {float(gvl):.3f} mgan_g {float(gl) if Dm is not None else 0:.3f} d {float(dl_):.3f} | wav mel {float(lm):.3f} stft {float(ls):.3f} G {float(lg):.3f} fm {float(lfm):.3f} D {float(ld):.3f} | {time.time()-t0:.0f}s {(time.time()-t0)/nb:.2f}s/step", flush=True)
    if a.bench and nb >= a.bench: break
    if step in KEEP: save(f"{H8}/ck/{a.name}_s{step}.pt", lite=True)
    if step % a.save_every == 0 or step == a.steps: save()
if not a.bench: save(); print("done", step, flush=True)

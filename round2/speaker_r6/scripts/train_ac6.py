"""Round 6 copy of train_ac5.py: adds --init CKPT (fine-tune from a trained acoustic model, same voices/methods list required), --gv_w (global-variance loss: per-band std over time of the predicted mel must match the target mel), --gan_w / --fm_w (small patch discriminator on 80-mel windows, least-squares GAN + feature matching, to fight over-smoothing), --real_frac (fraction of batch items drawn from real clips when mixing), --out NAME dir r6/ck. Use --noconv for real-only training.
Round 5 copy of train_ac4.py: adds --f0smooth K (moving average of the log-F0 target over K frames inside voiced stretches: the Seed-VC training clips wobble 295 cents (real clips 146), the model copied that). Round 4 copy of train_ac.py (adds --stop_w, --stop_boost, --stop_hold). Train the acoustic model on mel targets.  python train_ac.py --name r1 --steps 6000 [--stft 0.2 --voc ck/voc_ft.pt]"""
import argparse, pickle, time, json, numpy as np, torch, torch.nn.functional as F
import sys, os; sys.path.insert(0, os.path.expanduser("~/kamal/phonics-model/round2/speaker_tiny")); R6 = os.path.expanduser("~/kamal/phonics-model/round2/speaker_r6")
from common import *
from acoustic import Acoustic
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--steps", type=int, default=6000); ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--stretch", type=float, default=0.7); ap.add_argument("--edge_w", type=float, default=3.0)
ap.add_argument("--stft", type=float, default=0.0); ap.add_argument("--voc", default="ck/voc_ft.pt"); ap.add_argument("--noconv", action="store_true")
ap.add_argument("--methods", default="", help="comma list of converted methods to keep (default all)"); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--stop_w", type=float, default=0.0, help="loss weight of the first 10 frames of stop clips (burst)"); ap.add_argument("--stop_boost", type=float, default=1.0); ap.add_argument("--stop_hold", type=int, default=4); ap.add_argument("--f0", action="store_true"); ap.add_argument("--glide", action="store_true"); ap.add_argument("--glide_w", type=float, default=1.0); ap.add_argument("--delta_w", type=float, default=0.0); ap.add_argument("--D", type=int, default=128); ap.add_argument("--I", type=int, default=256); ap.add_argument("--data", default="data/items3.pkl"); ap.add_argument("--f0smooth", type=int, default=0); ap.add_argument("--init", default=""); ap.add_argument("--gv_w", type=float, default=0.0); ap.add_argument("--gan_w", type=float, default=0.0); ap.add_argument("--fm_w", type=float, default=2.0); ap.add_argument("--gan_start", type=int, default=0); ap.add_argument("--real_frac", type=float, default=0.0); ap.add_argument("--wd", type=float, default=0.01)
a = ap.parse_args(); dev = "cuda"; torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
d = pickle.load(open(a.data, "rb")); items, sids, voices, methods = d["items"], d["sids"], d["voices"], d["methods"]
SID = {s: i for i, s in enumerate(sids)}; VID = {v: i for i, v in enumerate(voices)}; MID = {m: i for i, m in enumerate(methods)}
mfe = MelFE().to(dev)
keep = set(a.methods.split(",")) if a.methods else None
tr = [i for i in items if i["split"] == "train" and (not a.noconv or i["kind"] == "real") and (keep is None or i["kind"] == "real" or i["method"] in keep)]
for it in tr:
    y = torch.tensor(pad256(it["wav"]))[None].to(dev)
    it["mel"] = mfe(y)[0].cpu(); it["wavp"] = pad256(it["wav"])
    if a.f0:
        from vocf0 import f0_track
        ft = f0_track(it["wavp"], it["mel"].shape[1])
        if a.f0smooth:
            k = a.f0smooth | 1; v = ft[1]; num = F.avg_pool1d((ft[0] * v)[None, None], k, 1, k // 2, count_include_pad=False)[0, 0]; den = F.avg_pool1d(v[None, None], k, 1, k // 2, count_include_pad=False)[0, 0]
            ft = torch.stack([num / den.clamp(min=1e-3) * v, v])
        it["mel"] = torch.cat([it["mel"], ft], 0)
MU, SD = -4.5, 2.5
cnt = {}; [cnt.__setitem__(i["sid"], cnt.get(i["sid"], 0) + 1) for i in tr]
GLS = {"oi-oy", "ow-ou", "long-a", "long-i", "long-o", "r-ear", "r-air", "r-ure", "aw-au", "r-or"}
STP = {"stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"}
w = np.array([1 / np.sqrt(cnt[i["sid"]]) * (a.glide_w if i["sid"] in GLS else 1.0) * (a.stop_boost if i["sid"] in STP else 1.0) for i in tr]); w /= w.sum()
print("train items", len(tr), "voices", len(voices), flush=True)
model = Acoustic(len(sids), len(voices), len(methods), a.D, a.I, f0=a.f0, glide=a.glide).to(dev); print("acoustic params", count(model), flush=True)
if a.init:
    ck0 = torch.load(a.init, map_location=dev); assert ck0["sids"] == sids and ck0["voices"] == voices and ck0["methods"] == methods, "init ckpt vocab differs"; model.load_state_dict(ck0["model"]); print("init from", a.init, flush=True)
opt = torch.optim.AdamW(model.parameters(), a.lr, betas=(0.9, 0.98), weight_decay=a.wd)
class PD(torch.nn.Module):
    """small patch discriminator on (B,1,80,T) mel windows; returns the feature maps and the patch scores"""
    def __init__(s):
        super().__init__(); ch = [1, 16, 32, 64, 64]; s.cs = torch.nn.ModuleList([torch.nn.utils.parametrizations.spectral_norm(torch.nn.Conv2d(ch[i], ch[i + 1], 3, (2, 1) if i < 3 else 1, 1)) for i in range(4)]); s.out = torch.nn.Conv2d(64, 1, 3, 1, 1)
    def forward(s, x):
        fs = []
        for c in s.cs: x = F.leaky_relu(c(x), 0.2); fs.append(x)
        return s.out(x), fs
D = None
if a.gan_w > 0:
    D = PD().to(dev); optD = torch.optim.AdamW(D.parameters(), a.lr * 0.5, betas=(0.5, 0.9))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / 300) * (0.5 * (1 + math.cos(math.pi * s / a.steps)) * 0.98 + 0.02))
voc = None
if a.stft > 0:
    if a.f0:
        from vocf0 import VocoderF0; voc = VocoderF0().to(dev)
    else: voc = Vocoder().to(dev)
    voc.load_state_dict(torch.load(a.voc, map_location=dev)["voc"]); voc.eval(); [p.requires_grad_(False) for p in voc.parameters()]


def stretch(mel, f, hold=4):
    """hold-stretch: keep the first/last frames (onset, release), resample the middle linearly."""
    Fn = mel.shape[1]
    h, t = min(hold, Fn // 4), min(6, Fn // 4)
    nn_ = max(2, int(round(Fn * f))) - h - t
    mid = mel[:, h:Fn - t]
    if mid.shape[1] < 2 or nn_ < 2: return mel
    mid = F.interpolate(mid[None], size=nn_, mode="linear", align_corners=True)[0]
    return torch.cat([mel[:, :h], mid, mel[:, Fn - t:]], 1)

t0 = time.time()
for step in range(a.steps):
    idx = rng.choice(len(tr), a.bs, p=w)
    if a.real_frac > 0:
        ri = np.array([j for j, i_ in enumerate(tr) if i_["kind"] == "real"]); k_ = int(round(a.bs * a.real_frac)); idx[:k_] = rng.choice(ri, k_)
    mels, sidl, vl, ml, nl, plain, stpl = [], [], [], [], [], [], []
    for j in idx:
        it = tr[j]; m = it["mel"]; st = False
        if rng.random() < a.stretch and m.shape[1] >= 8:
            m = stretch(m, float(np.exp(rng.uniform(np.log(0.6), np.log(1.7)))), a.stop_hold if it["sid"] in STP else 4); st = True
        mels.append(m); nl.append(m.shape[1]); sidl.append(SID[it["sid"]]); vl.append(VID[it["voice"]]); ml.append(MID[it["method"]]); plain.append(not st); stpl.append(it["sid"] in STP)
    Fm = max(nl); M = torch.zeros(a.bs, NMEL + (2 if a.f0 else 0), Fm); 
    for b, m in enumerate(mels): M[b, :, :m.shape[1]] = m
    M = M.to(dev); nfr = torch.tensor(nl, device=dev)[:, None]
    pred, valid = model(torch.tensor(sidl, device=dev)[:, None], nfr, torch.tensor(vl, device=dev), torch.tensor(ml, device=dev))
    tgt = M.clone(); tgt[:, :NMEL] = (M[:, :NMEL] - MU) / SD
    wt = valid.float().clone()
    for b, n in enumerate(nl):
        wt[b, :min(4, n)] *= a.edge_w; wt[b, max(0, n - 4):n] *= a.edge_w
        if a.stop_w > 0 and stpl[b]: wt[b, :min(10, n)] = valid[b, :min(10, n)].float() * a.stop_w
    loss = (((pred[:, :NMEL] - tgt[:, :NMEL]).abs().mean(1)) * wt).sum() / wt.sum()
    if a.delta_w > 0:
        dm = (wt[:, 1:] * wt[:, :-1] > 0).float()
        dl = ((pred[:, :NMEL, 1:] - pred[:, :NMEL, :-1]) - (tgt[:, :NMEL, 1:] - tgt[:, :NMEL, :-1])).abs().mean(1)
        loss = loss + a.delta_w * (dl * dm).sum() / dm.sum().clamp(min=1)
    if a.f0:
        vt = (tgt[:, NMEL + 1] > 0.5).float()
        loss = loss + 5 * (((pred[:, NMEL] - tgt[:, NMEL]).abs() * vt * wt).sum() / (vt * wt).sum().clamp(min=1)) + 2 * (((pred[:, NMEL + 1] - tgt[:, NMEL + 1]).abs() * wt).sum() / wt.sum())
    gvl = torch.zeros(()); gl = torch.zeros(()); dl_ = torch.zeros(())
    if a.gv_w > 0:
        vm = valid.float()[:, None, :]; nn_ = vm.sum(2).clamp(min=2); P_ = pred[:, :NMEL]; T_ = tgt[:, :NMEL]
        mp = (P_ * vm).sum(2, keepdim=True) / nn_[:, :, None] if False else (P_ * vm).sum(2, keepdim=True) / nn_.unsqueeze(2); mt = (T_ * vm).sum(2, keepdim=True) / nn_.unsqueeze(2)
        sp = (((P_ - mp) ** 2 * vm).sum(2) / nn_ + 1e-4).sqrt(); st_ = (((T_ - mt) ** 2 * vm).sum(2) / nn_ + 1e-4).sqrt()
        gvl = (sp - st_).abs().mean(); loss = loss + a.gv_w * gvl
    if D is not None and step >= a.gan_start:
        Lw = int(min(24, min(nl))); 
        if Lw >= 8:
            st0 = [int(rng.integers(0, n - Lw + 1)) for n in nl]
            fk = torch.stack([pred[b, :NMEL, s0:s0 + Lw] for b, s0 in enumerate(st0)])[:, None]; rl = torch.stack([tgt[b, :NMEL, s0:s0 + Lw] for b, s0 in enumerate(st0)])[:, None]
            dr, _ = D(rl); df, _ = D(fk.detach()); dl_ = ((dr - 1) ** 2).mean() + (df ** 2).mean(); optD.zero_grad(); dl_.backward(); optD.step()
            dfk, ffk = D(fk); _, frl = D(rl); gl = ((dfk - 1) ** 2).mean() + a.fm_w * sum((x - y.detach()).abs().mean() for x, y in zip(ffk, frl)); loss = loss + a.gan_w * gl
    lst = torch.zeros(())
    if voc is not None:
        pm = pred[:, :NMEL] * SD + MU; ls = []
        for b in range(a.bs):
            if plain[b]:
                n = nl[b]; y = fit(voc(pm[b:b + 1, :, :n], torch.stack([pred[b, NMEL] * (pred[b, NMEL + 1] > 0.5), (pred[b, NMEL + 1] > 0.5).float()])[None, :, :n]) if a.f0 else voc(pm[b:b + 1, :, :n]), (n - 1) * HOP); ref = torch.tensor(tr[idx[b]]["wavp"][:(n - 1) * HOP], device=dev)[None]
                ls.append(mr_stft(y, fit(ref, y.shape[1])))
        if ls: lst = torch.stack(ls).mean(); loss = loss + a.stft * lst
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    if step % 250 == 0: print(f"step {step} loss {loss.item():.4f} gv {float(gvl):.3f} gan_g {float(gl):.3f} d {float(dl_):.3f} t {time.time()-t0:.0f}s", flush=True)
torch.save({"model": model.state_dict(), "args": vars(a), "voices": voices, "methods": methods, "sids": sids, "MU": MU, "SD": SD, "D": a.D, "I": a.I, "f0": a.f0, "glide": a.glide}, f"{R6}/ck/ac_{a.name}.pt")
print("saved")

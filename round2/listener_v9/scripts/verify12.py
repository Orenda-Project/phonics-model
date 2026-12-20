"""v11 copy of verify6.py (teacher-fix pipeline): reads/writes listener_v9/runs/NAME/{final.pt,verifier.pt}; adds same-voice muh + cross-voice added-vowel clips as BAD rows; no eval-pack scoring at the end.
(original) v6 try (b): per-target verifier p(correct | clip embedding, asked sound) on a FROZEN v6 classifier, trained with pair-specific hard negatives:
   the same clip asked as its near partner (m/n, e/i, b/p, d/g, k/t, ch/sh ... from NEAR_KEYS) 50%, as the classifier's top wrong sound 20%, random 30%;
   letter-name / added-vowel / artefact / two-sound clips asked as their intended sound. Then scores the eval pack -> preds/ver_NAME.npz (use metrics6.py ver_NAME pc).
   python verify6.py NAME --data hil,r2 [--epochs 12]"""
import os, sys, json, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.dont_write_bytecode = True
HERE9 = os.path.dirname(os.path.abspath(__file__)); V9R = os.path.dirname(HERE9); V7S = os.path.join(os.path.dirname(V9R), "listener_v7", "scripts")
sys.path.insert(0, V7S); sys.path.insert(0, HERE9)
from lib6 import *
import ds11, ds12
from data import SegData, Pack, finish, collate, fit_window
from model import Listener
import pickle
from evalsets import NEAR_KEYS
ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--php", type=int, default=0); ap.add_argument("--data", default="hil"); ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--reps", type=int, default=40); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--avc", type=int, default=int(os.environ.get("VERIFY_AVC", "0")), help="in-domain (chk-train phone clip + hillenbrand tail) added-vowel BAD rows (ds11.AVc)"); ap.add_argument("--muh", type=int, default=12000, help="same-voice muh + cross-voice added-vowel clips (ds11) used as extra BAD rows, asked as their consonant")
a = ap.parse_args(); dev = "cuda"; D = set(a.data.split(","))
reg = [json.loads(l) for l in open(os.path.join(V6, "registry6.jsonl"))]; neg = [json.loads(l) for l in open(os.path.join(V6, "neg6.jsonl"))]
tr = [r for r in reg if r["split"] == "train" and ((r["arm"] == "base" and (r["src"] != "hillenbrand" or "hil" in D)) or r["arm"] in D)]
for r in tr: r["wave"] = load16(r["path"])
st = [dict(wave=load16(r["path"]), sid=r["intended"]) for r in neg if r["split"] == "train" and r["kind"] != "jugnu_known_wrong"]
vow = [r["wave"] for r in tr if r["sid"] in ("short-u", "r-er", "short-i", "short-e", "short-o", "schwa") and len(r["wave"]) < 0.9 * SR]
model = Listener("xlsr", pretrained=False, mask_p=0.0).to(dev); model.load_state_dict(torch.load(os.path.join(V9R, "runs", a.name, "final.pt"), map_location="cpu")); model.eval()
@torch.no_grad()
def feats(waves, aug=False, seed=0):
    Fs, Ls = [], []
    for i in range(0, len(waves), 64):
        ws, lo, hi = [], [], []
        for j, x in enumerate(waves[i:i + 64]):
            rng = np.random.default_rng(seed * 100003 + i + j); x = prep(x) if not aug else (prep(x) if rng.random() < .7 else x / (np.abs(x).max() + 1e-9) * .9)
            if aug: w, l, h = finish(x, rng, True, 1.0)
            else: w, l, h = fit_window(x)
            ws.append(w); lo.append(l); hi.append(h)
        with torch.autocast("cuda", dtype=torch.bfloat16): lg, f = model(torch.from_numpy(np.stack(ws)).to(dev), torch.tensor(lo, device=dev), torch.tensor(hi, device=dev), return_feat=True)
        Fs.append(f.float().cpu()); Ls.append(lg.float().cpu())
    return torch.cat(Fs), torch.cat(Ls)
rng = np.random.default_rng(5); rows = []   # (F, L, y_true(sound clip says) or -1, ask-sound, kind)
def add(waves, ys, asks, kind):
    f, l = feats(waves, True, len(rows)); rows.append((f, l, np.array(ys), np.array(asks), kind))
rw = [r["wave"] for r in tr for _ in range(a.reps // 4)]; ry = [S2I[r["accept"][int(rng.integers(len(r["accept"])))]] for r in tr for _ in range(a.reps // 4)]
add(rw, ry, ry, "true")
dw, dy = [], []
for _ in range(len(tr) * a.reps // 8):
    r = tr[int(rng.integers(len(tr)))]; x = r["wave"]; u = rng.random()
    if u < .4: x = artefact(x, list(ARTS)[int(rng.integers(len(ARTS)))], rng)
    elif u < .75 and r["sid"] in CONSONANT and vow: x = added_vowel(x, vow[int(rng.integers(len(vow)))], rng)
    else: o = tr[int(rng.integers(len(tr)))]; x = two_sounds(prep(x)[:int(.6 * SR)], prep(o["wave"])[:int(.6 * SR)], rng)
    dw.append(x); dy.append(S2I[r["sid"]])
add(dw, dy, dy, "bad")
add([r["wave"] for r in st for _ in range(a.reps // 2)], [S2I[r["sid"]] for r in st for _ in range(a.reps // 2)], [S2I[r["sid"]] for r in st for _ in range(a.reps // 2)], "bad")
packs = [Pack(os.path.join(R2, "listener_v4", "work", n)) for n in ("so762", "cp")]; ds = SegData(packs, ("train",), True, None, 11, 1.0); idx = np.random.default_rng(6).choice(len(ds), 40000, p=ds.weights)
ld = torch.utils.data.DataLoader(torch.utils.data.Subset(ds, idx.tolist()), batch_size=96, num_workers=8, collate_fn=collate, worker_init_fn=lambda i: torch.set_num_threads(1)); Fs, Ls, Ys = [], [], []
with torch.no_grad():
    for x, lo, hi, y in ld:
        with torch.autocast("cuda", dtype=torch.bfloat16): lg, f = model(x.to(dev), lo.to(dev), hi.to(dev), return_feat=True)
        Fs.append(f.float().cpu()); Ls.append(lg.float().cpu()); Ys.append(y)
rows.append((torch.cat(Fs), torch.cat(Ls), torch.cat(Ys).numpy(), torch.cat(Ys).numpy(), "true_phone"))
# ---- v11: the teacher accepts added-vowel / schwa ("muh") clips, so give the verifier many of them as BAD rows (asked as the consonant the clip starts with): same-voice muh and cross-voice added vowel (ds11 Muh / AVn), train speakers only
if a.muh > 0:
    cuts = ds11.unused_cuts(print); mh, av = ds11.Muh(cuts), ds11.AVn(cuts); mu_, av_ = np.random.default_rng(9).choice(len(mh), a.muh // 2, p=mh.weights), np.random.default_rng(10).choice(len(av), a.muh // 2, p=av.weights)
    for dsx, idx in ((mh, mu_), (av, av_)):
        ldx = torch.utils.data.DataLoader(torch.utils.data.Subset(dsx, idx.tolist()), batch_size=96, num_workers=6, collate_fn=collate, worker_init_fn=lambda i: torch.set_num_threads(1)); Fm, Lm, Ym = [], [], []
        with torch.no_grad():
            for x, lo, hi, y in ldx:
                with torch.autocast("cuda", dtype=torch.bfloat16): lg, f = model(x.to(dev), lo.to(dev), hi.to(dev), return_feat=True)
                Fm.append(f.float().cpu()); Lm.append(lg.float().cpu()); Ym.append(y - 2000)
        Ym = torch.cat(Ym).numpy(); rows.append((torch.cat(Fm), torch.cat(Lm), Ym, Ym, "bad")); print("muh/av bad rows", len(Ym), flush=True)
if a.avc > 0:
    avc = ds11.AVc(print); ix = np.random.default_rng(11).choice(len(avc), a.avc, p=avc.weights)
    ldx = torch.utils.data.DataLoader(torch.utils.data.Subset(avc, ix.tolist()), batch_size=96, num_workers=6, collate_fn=collate, worker_init_fn=lambda i: torch.set_num_threads(1)); Fm, Lm, Ym = [], [], []
    with torch.no_grad():
        for x, lo, hi, y in ldx:
            with torch.autocast("cuda", dtype=torch.bfloat16): lg, f = model(x.to(dev), lo.to(dev), hi.to(dev), return_feat=True)
            Fm.append(f.float().cpu()); Lm.append(lg.float().cpu()); Ym.append(y - 2000)
    Ym = torch.cat(Ym).numpy(); rows.append((torch.cat(Fm), torch.cat(Lm), Ym, Ym, "bad")); print("avc bad rows", len(Ym), flush=True)
if a.php > 0:   # v12: phone-ised CLEAN correct clips (and phone-ised added-vowel negatives) so the phone channel is not evidence of wrong
    cuts = ds11.unused_cuts(print); ph = ds12.PHP(cuts, print); ix = np.random.default_rng(12).choice(len(ph), a.php, p=ph.weights); pn = ds12.PHN(cuts); jx = np.random.default_rng(13).choice(len(pn), a.php // 3, p=pn.weights)
    for dsx, idx_, kind in ((ph, ix, "pos"), (pn, jx, "neg")):
        ldx = torch.utils.data.DataLoader(torch.utils.data.Subset(dsx, idx_.tolist()), batch_size=96, num_workers=6, collate_fn=collate, worker_init_fn=lambda i: torch.set_num_threads(1)); Fm, Lm, Ym = [], [], []
        with torch.no_grad():
            for x, lo, hi, y in ldx:
                with torch.autocast("cuda", dtype=torch.bfloat16): lg, f = model(x.to(dev), lo.to(dev), hi.to(dev), return_feat=True)
                Fm.append(f.float().cpu()); Lm.append(lg.float().cpu()); Ym.append(y)
        Ym = torch.cat(Ym).numpy(); Fm = torch.cat(Fm); Lm = torch.cat(Lm)
        if kind == "pos":   # PL cuts (1000+s) are only kept when the teacher top-1 agrees
            pl_ = Ym >= 1000; Yp = np.where(pl_, Ym - 1000, Ym); ok = ~pl_ | (Lm[:, :47].argmax(1).numpy() == Yp); rows.append((Fm[torch.tensor(ok)], Lm[torch.tensor(ok)], Yp[ok], Yp[ok], "true_phone")); print("phone-ised true rows", int(ok.sum()), flush=True)
        else: Ym = Ym - 2000; rows.append((Fm, Lm, Ym, Ym, "bad")); print("phone-ised bad rows", len(Ym), flush=True)
TF = torch.cat([r[0] for r in rows]).to(dev); TL = torch.cat([r[1] for r in rows]).to(dev); TY = np.concatenate([r[2] for r in rows]); TK = np.concatenate([[r[4]] * len(r[2]) for r in rows]); TA = np.concatenate([r[3] for r in rows])
mu, sd = TF.mean(0, keepdim=True), TF.std(0, keepdim=True) + 1e-4; print("rows", len(TY), {k: int((TK == k).sum()) for k in set(TK)}, flush=True)
NEARI = [[S2I[x] for x in NEAR_KEYS[s]] for s in SIDS]; near_arr = np.full((47, 5), -1)
for s in range(47): near_arr[s, :len(NEARI[s])] = NEARI[s]
near_n = np.array([len(x) for x in NEARI])
class Verif(nn.Module):
    def __init__(s, D=2048):
        super().__init__(); s.f = nn.Sequential(nn.Dropout(0.3), nn.Linear(D, 384), nn.GELU()); s.emb = nn.Embedding(47, 64); s.net = nn.Sequential(nn.Linear(384 + 64 + 5, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))
    def forward(s, f, lg, k):
        lp = F.log_softmax(lg, -1); lpk = lp.gather(1, k[:, None]); mx = lp[:, :47].max(1, keepdim=True).values
        ex = torch.cat([lpk, mx, lpk - mx, lp[:, 47:48], (lp[:, :47] > lpk).float().sum(1, keepdim=True) / 47], 1)
        return s.net(torch.cat([s.f((f - mu) / sd), s.emb(k), ex], 1)).squeeze(1)
true = np.where(np.isin(TK, ["true", "true_phone"]))[0]; bad = np.where(TK == "bad")[0]
tl = TL[torch.tensor(true, device=dev)].clone(); tl[torch.arange(len(true)), torch.tensor(TY[true], device=dev)] = -1e9; TOPW = tl[:, :47].argmax(1).cpu().numpy()
def pairs(rng):
    y = TY[true]; r = rng.random(len(true)); nn_ = near_arr[y, (rng.random(len(true)) * near_n[y]).astype(int)]; rnd = rng.integers(0, 47, len(true)); rnd = np.where(rnd == y, (rnd + 1) % 47, rnd)
    kk = np.where(r < .5, nn_, np.where(r < .7, TOPW, rnd))
    I = np.concatenate([true, true, bad, bad]); K = np.concatenate([TA[true], kk, TA[bad], rng.integers(0, 47, len(bad))]); T = np.concatenate([np.ones(len(true)), np.zeros(len(true)), np.zeros(len(bad)), np.zeros(len(bad))])
    W = np.concatenate([np.ones(len(true)), np.ones(len(true)), np.full(len(bad), 2.0), np.ones(len(bad)) * .5]); return I, K, T.astype(np.float32), W.astype(np.float32)
models = []
for seed in range(a.seeds):
    torch.manual_seed(seed); r_ = np.random.default_rng(100 + seed); m_ = Verif().to(dev); opt = torch.optim.AdamW(m_.parameters(), 1e-3, weight_decay=0.02)
    for ep in range(a.epochs):
        I, K, T, W = pairs(r_); perm = r_.permutation(len(I)); m_.train(); tot = 0
        for b in range(0, len(I), 2048):
            j = perm[b:b + 2048]; jj = torch.tensor(I[j], device=dev); o = m_(TF[jj], TL[jj], torch.tensor(K[j], device=dev))
            loss = (F.binary_cross_entropy_with_logits(o, torch.tensor(T[j], device=dev), reduction="none") * torch.tensor(W[j], device=dev)).mean(); opt.zero_grad(); loss.backward(); opt.step(); tot += loss.item()
        for g in opt.param_groups: g["lr"] *= .8
    print("seed", seed, "loss", round(tot / (len(I) / 2048), 4), flush=True); models.append(m_.eval())
torch.save({"states": [m.state_dict() for m in models], "mu": mu.cpu(), "sd": sd.cpu()}, os.path.join(V9R, "runs", a.name, "verifier.pt"))
print("saved verifier", os.path.join(V9R, "runs", a.name, "verifier.pt"))

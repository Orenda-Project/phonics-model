"""Round 2: TINY on-device listener. Small CNN on log-mel (computed inside the model from a 16 kHz waveform), < 5 MB, trained on the same rows
as the big listener 'real_conv' arm, optionally with the big model's soft outputs as extra targets (distillation). Same held-out tests.
   python train_tiny.py --tag distill --alpha 0.5      (alpha 0 = hard labels only)
Needs ../probs_real_conv.npz (from final_eval.py) for the soft targets and ../emb_<enc>_index.json for the row order."""
import os, sys, json, argparse, time
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pylib"))
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F, torchaudio
import feats, make_tables
from lib import *
from evalkit import eval_all
import run_listener as RL
HERE = os.path.dirname(os.path.abspath(__file__)); L = os.path.join(HERE, "..")
ap = argparse.ArgumentParser(); ap.add_argument("--tag", default="distill"); ap.add_argument("--alpha", type=float, default=0.5); ap.add_argument("--epochs", type=int, default=35)
ap.add_argument("--teacher", default="probs_real_conv.npz"); ap.add_argument("--T", type=float, default=2.0)
a = ap.parse_args()
dev = "cuda"
info, near = RL.info, RL.near

class Tiny(nn.Module):
    """waveform [B,T] 16 kHz -> log-probs [B,48]. Log-mel front end inside (64 mels, 25 ms window, 10 ms hop), per-clip normalisation."""
    def __init__(self, c=(24, 48, 80, 112)):
        super().__init__()
        self.mel = torchaudio.transforms.MelSpectrogram(16000, n_fft=400, hop_length=160, n_mels=64, f_min=40, f_max=7600)
        def dw(i, o, s):
            return nn.Sequential(nn.Conv2d(i, i, 3, s, 1, groups=i, bias=False), nn.Conv2d(i, o, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU())
        self.net = nn.Sequential(nn.Conv2d(1, c[0], 3, 2, 1, bias=False), nn.BatchNorm2d(c[0]), nn.ReLU(), dw(c[0], c[1], 2), dw(c[1], c[1], 1), dw(c[1], c[2], 2), dw(c[2], c[2], 1), dw(c[2], c[3], (2, 1)), dw(c[3], c[3], 1))
        self.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(c[3] * 2, 48))
    def forward(self, w, lengths=None):
        x = torch.log(self.mel(w) + 1e-6)                                  # [B, 64, F]
        x = (x - x.mean((1, 2), keepdim=True)) / (x.std((1, 2), keepdim=True) + 1e-5)
        h = self.net(x[:, None])                                           # [B, C, f, t]
        h = h.mean(2)                                                      # [B, C, t]
        if lengths is not None:
            t = h.shape[-1]; tl = (lengths // 160 // 4).clamp(min=1, max=t)
            m = (torch.arange(t, device=w.device)[None] < tl[:, None]).float()[:, None]
            mean = (h * m).sum(-1) / m.sum(-1); mx = (h - 1e4 * (1 - m)).max(-1).values
        else:
            mean, mx = h.mean(-1), h.max(-1).values
        return F.log_softmax(self.fc(torch.cat([mean, mx], -1)), -1)

# ---- waveform store aligned to the embedding index
enc0 = "wavlm"
idx = json.load(open(os.path.join(L, f"emb_{enc0}_index.json")))
idx = [tuple(x) for x in idx]
paths = {i: p for i, p, k, r in make_tables.items()}
auglist = {}
def wave(r):
    i, aug = idx[r]
    if aug == 0: return feats.load16(paths[i])
    if i not in auglist: auglist[i] = np.load(os.path.join(make_tables.AUG, make_tables.key(i) + ".npy"), allow_pickle=True)
    return auglist[i][aug - 1].astype(np.float32)
tz = np.load(os.path.join(L, a.teacher)); Pt = tz["P"]
assert [str(x) for x in tz["ids"][:5]] == [i for i, _ in idx[:5]]
ids_arr = [i for i, _ in idx]
lab = np.array([info[i]["label"] if i in info else -1 for i in ids_arr]); fold = np.array([(info[i]["fold"] if (i in info and info[i]["fold"] is not None) else -1) for i in ids_arr])
tr_all = RL.rows_for("real_conv", idx)
need = sorted(set(tr_all) | {r for r, (i, a_) in enumerate(idx) if a_ == 0 and i in info})
W = {r: wave(r) for r in need}
print("waveforms", len(W), flush=True)

def batchify(rows):
    ws = [W[r] for r in rows]; n = max(len(x) for x in ws)
    x = np.zeros((len(ws), n), np.float32)
    for k, w_ in enumerate(ws): x[k, :len(w_)] = w_
    return torch.tensor(x, device=dev), torch.tensor([len(w_) for w_ in ws], device=dev)

def specaug(x):
    if np.random.rand() < 0.0: return x
    return x

def train(rows, seed=0):
    torch.manual_seed(seed); np.random.seed(seed)
    m = Tiny().to(dev); opt = torch.optim.AdamW(m.parameters(), 2e-3, weight_decay=1e-2)
    steps = a.epochs * ((len(rows) + 63) // 64); sched = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps)
    soft = torch.tensor(np.log(Pt[rows] + 1e-6), device=dev); soft = F.softmax(soft / a.T, -1)
    y = torch.tensor(lab[rows], device=dev)
    for ep in range(a.epochs):
        m.train(); perm = np.random.permutation(len(rows))
        for i in range(0, len(rows), 64):
            b = perm[i:i + 64]; x, ln = batchify(rows[b])
            lp = m(x, ln)
            loss = (1 - a.alpha) * F.nll_loss(lp, y[b]) * 1.0
            loss = loss + (a.alpha * a.T ** 2 * F.kl_div(F.log_softmax(lp / a.T, -1), soft[b], reduction="batchmean") if a.alpha > 0 else 0)
            if a.alpha > 0: loss = loss + 0 
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
    return m.eval()

def predict(m, rows):
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), 128):
            x, ln = batchify(rows[i:i + 128]); out.append(m(x, ln).exp().cpu().numpy())
    return np.concatenate(out)

t0 = time.time()
clean = lambda pred: np.array([r for r, (i, a_) in enumerate(idx) if a_ == 0 and i in info and pred(info[i])])
real_oof = clean(lambda m_: m_["kind"] == "real" and m_["role"] == "train"); val_rows = clean(lambda m_: m_["role"] == "val")
id2row = {i: r for r, (i, a_) in enumerate(idx) if a_ == 0 and i in info}
P_oof = np.zeros((len(idx), 48), np.float32); P_val = np.zeros((len(val_rows), 48), np.float32)
for f in range(4):
    tr = tr_all[fold[tr_all] != f]; te = real_oof[fold[real_oof] == f]
    m = train(tr, f); P_oof[te] = predict(m, te); P_val += predict(m, val_rows) / 4
    print("fold", f, round(time.time() - t0), flush=True)
cs = P_oof[real_oof, lab[real_oof]]
near_c = [n for n in near if n["role"] == "calib"]
ws = np.concatenate([[P_oof[id2row[n["src"]]][n["intended"]] for n in near_c], P_val[np.arange(len(val_rows)), [info[ids_arr[r]]["intended"] for r in val_rows]]])
t_h = {x: thr_for(ws, x) for x in (0.10, 0.05)}; t_low = float(np.quantile(cs, 0.05))
ms = [train(tr_all, 0)]
allclean = np.array(sorted(id2row.values()))
P = np.zeros((len(idx), 48), np.float32); P[allclean] = np.mean([predict(m_, allclean) for m_ in ms], 0)
res = eval_all(P, idx, info, near, t_h, t_low)
res["oof_top1"] = float((P_oof[real_oof].argmax(1) == lab[real_oof]).mean()); res["params"] = sum(p.numel() for p in ms[0].parameters())
res["tag"] = a.tag; res["alpha"] = a.alpha; res["train_s"] = time.time() - t0
json.dump(res, open(os.path.join(HERE, f"results_{a.tag}.json"), "w"), indent=1)
torch.save({"state": ms[0].state_dict(), "t_honest": t_h, "t_low": t_low}, os.path.join(HERE, f"tiny_{a.tag}.pt"))
print(json.dumps({k: res[k] for k in ("T1", "T2", "params")}, indent=0), json.dumps(res["verify"]["honest@10"]), flush=True)

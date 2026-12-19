"""Train + export the tiny added-vowel detector.   (2026-12-19)  nice -n 10 python -I train_av.py NAME [--sid 1] [--ch 16] [--ep 12]
Input = the listener's log-mel [1,1,64,98] (listener_v4_features.prepare) + optional consonant sid; output p(vowel after the sound) in [0,1]. ONNX opset 13, BN folded by eval-mode export.
Data: listener_v9/av/av_{train,val}.npz from build_av.py (train-split speakers; val = held-out train-split speakers).  Writes listener_v9/av/NAME/{av.onnx, av.pt, train.log, info.json}"""
import os, sys, json, time, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.dont_write_bytecode = True
R = os.path.expanduser("~/kamal/phonics-model/round2"); AV = R + "/listener_v9/av"; DATA = R + "/listener_v9/" + os.environ.get("AVDIR", "av")   # data folder (AVDIR), outputs always under av/NAME
ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--sid", type=int, default=1); ap.add_argument("--ch", type=int, default=16); ap.add_argument("--ep", type=int, default=12); ap.add_argument("--bs", type=int, default=256); ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--threads", type=int, default=6); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); torch.set_num_threads(a.threads); torch.manual_seed(a.seed); np.random.seed(a.seed)
OUT = f"{AV}/{a.name}"; os.makedirs(OUT, exist_ok=True); LOG = open(OUT + "/train.log", "a")
def P(*x): s = " ".join(map(str, x)); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
class Net(nn.Module):
    def __init__(s, c=16, use_sid=True):
        super().__init__(); s.use_sid = use_sid
        def blk(i, o): return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=False), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        s.f = nn.Sequential(blk(1, c), blk(c, 2 * c), blk(2 * c, 3 * c), blk(3 * c, 4 * c)); s.emb = nn.Embedding(47, 8); T = 98 // 16
        s.t = nn.Sequential(nn.Conv1d(4 * c, 4 * c, 3, padding=1), nn.ReLU())
        s.fc = nn.Sequential(nn.Dropout(0.2), nn.Linear(4 * c * T + (8 if use_sid else 0), 64), nn.ReLU(), nn.Linear(64, 1))
    def forward(s, x, sid):
        h = s.f(x).mean(2); h = s.t(h).flatten(1)
        if s.use_sid: h = torch.cat([h, s.emb(sid)], 1)
        return s.fc(h).squeeze(1)
class Export(nn.Module):
    def __init__(s, n): super().__init__(); s.n = n
    def forward(s, logmel, sid): return torch.sigmoid(s.n(logmel, sid))
def auc(p, y):
    o = np.argsort(p); r = np.empty(len(p)); r[o] = np.arange(len(p)); n1 = y.sum(); n0 = len(y) - n1; return float((r[y == 1].sum() - n1 * (n1 - 1) / 2) / (n1 * n0))
if __name__ == "__main__":
    tr = np.load(DATA + "/av_train.npz"); va = np.load(DATA + "/av_val.npz"); Xt = torch.from_numpy(tr["X"]); yt = torch.from_numpy(tr["y"].astype(np.float32)); st = torch.from_numpy(tr["sid"].astype(np.int64))
    Xv = torch.from_numpy(va["X"]); yv = va["y"]; sv = torch.from_numpy(va["sid"].astype(np.int64)); P("train", tuple(Xt.shape), "val", tuple(Xv.shape), "args", vars(a))
    assert np.isfinite(tr["X"][:2000].astype(np.float32)).all()
    net = Net(a.ch, bool(a.sid)); P("params", sum(p.numel() for p in net.parameters())); opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-2)
    n = len(Xt); steps = a.ep * (n // a.bs); sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps); best = 9; t0 = time.time()
    def predict(X, s):
        net.eval(); out = []
        with torch.no_grad():
            for i in range(0, len(X), 1024): out.append(torch.sigmoid(net(X[i:i + 1024].float()[:, None], s[i:i + 1024])).numpy())
        net.train(); return np.concatenate(out)
    for ep in range(a.ep):
        perm = torch.randperm(n); tl = 0
        for i in range(n // a.bs):
            ix = perm[i * a.bs:(i + 1) * a.bs]; x = Xt[ix].float()[:, None]
            if torch.rand(1) < 0.5: x = x + 0.3 * torch.randn(len(x), 1, 64, 1)   # per-band gain jitter
            loss = F.binary_cross_entropy_with_logits(net(x, st[ix]), yt[ix]); opt.zero_grad(); loss.backward(); opt.step(); sch.step(); tl += loss.item()
        p = predict(Xv, sv); vl = float(-np.mean(yv * np.log(p + 1e-7) + (1 - yv) * np.log(1 - p + 1e-7)))
        P(f"ep {ep} train loss {tl / (n // a.bs):.4f} val loss {vl:.4f} val acc {((p > .5) == yv).mean():.4f} val auc {auc(p, yv):.4f}  {time.time() - t0:.0f}s")
        if vl < best: best = vl; torch.save(net.state_dict(), OUT + "/av.pt")
    net.load_state_dict(torch.load(OUT + "/av.pt")); net.eval(); pb = predict(Xv, sv); net.eval()
    for sname in sorted(set(va["src"])): mk = va["src"] == sname; P(f"val by source {sname}: n {int(mk.sum())} acc {((pb[mk] > .5) == yv[mk]).mean():.3f} flagged-clean(y=0) {(pb[mk & (yv == 0)] > .5).mean():.3f} caught(y=1) {(pb[mk & (yv == 1)] > .5).mean():.3f}")
    ex = Export(net).eval(); dx = torch.zeros(1, 1, 64, 98); ds = torch.zeros(1, dtype=torch.long)
    torch.onnx.export(ex, (dx, ds), OUT + "/av.onnx", input_names=["logmel", "sid"], output_names=["p_vowel"], opset_version=13, dynamic_axes=None, dynamo=False)
    import onnxruntime as ort; so = ort.SessionOptions(); so.intra_op_num_threads = 1; sess = ort.InferenceSession(OUT + "/av.onnx", so); xb = Xv[:64].float()[:, None]; sb = sv[:64]
    d = max(abs(float(sess.run(None, {"logmel": xb[i:i + 1].numpy(), "sid": sb[i:i + 1].numpy()})[0][0]) - float(ex(xb[i:i + 1], sb[i:i + 1]))) for i in range(64))
    t = time.time()
    for _ in range(200): sess.run(None, {"logmel": xb[:1].numpy(), "sid": sb[:1].numpy()})
    ms = (time.time() - t) / 200 * 1000; info = dict(onnx_mb=os.path.getsize(OUT + "/av.onnx") / 1e6, params=sum(p.numel() for p in net.parameters()), parity_max_abs_diff=d, cpu_ms_1thread=ms, best_val_loss=best, args=vars(a))
    json.dump(info, open(OUT + "/info.json", "w"), indent=1); P(json.dumps(info))

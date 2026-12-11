"""listener v4: distil the big model into TinyNet (log-mel CNN, ~1 MB), train on ALL data (cut phones + isolated real + converted + negatives) with the teacher's soft outputs.
   python train_tiny.py --teacher runs/r2_x/final.pt --enc hubert --name tiny1 --steps 8000"""
import os, sys, json, time, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v4lib import *
from data import *
from model import Listener
from tiny import *
import evalsets, evaluate
ap = argparse.ArgumentParser()
ap.add_argument("--teacher", required=True); ap.add_argument("--enc", default="hubert"); ap.add_argument("--name", default="tiny1")
ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--bs", type=int, default=96); ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--workers", type=int, default=10)
ap.add_argument("--mix", default="0.12,0.06,0.04,0.78", help="real iso, converted iso, negatives, cut phones"); ap.add_argument("--T", type=float, default=2.0); ap.add_argument("--alpha", type=float, default=0.7)
ap.add_argument("--extra", default=os.path.join(R2, "voices", "manifest.jsonl")); ap.add_argument("--hard-only", action="store_true")
a = ap.parse_args()
OUT = os.path.join(os.environ.get("RUNS_ROOT", os.path.join(V4, "runs")), a.name); os.makedirs(OUT, exist_ok=True); log = open(os.path.join(OUT, "train.log"), "a")
def P_(*x):
    s = " ".join(str(i) for i in x); print(s, flush=True); log.write(s + "\n"); log.flush()
P_("args", vars(a)); torch.manual_seed(0)
packs = [Pack(os.path.join(V4, "work", n)) for n in ("so762", "cp")]
dev = "cuda"
teacher = Listener(a.enc, pretrained=False, mask_p=0.0).to(dev); teacher.load_state_dict(torch.load(a.teacher, map_location="cpu")); teacher.eval()
for p in teacher.parameters(): p.requires_grad = False
class TinyWrap(nn.Module):
    def __init__(self): super().__init__(); self.mel = LogMelTorch(); self.net = TinyNet()
    def forward(self, x, lo=None, hi=None):
        with torch.autocast("cuda", enabled=False): return self.net(self.mel(x.float()).unsqueeze(1))
stu = TinyWrap().to(dev)
items, n_extra = evalsets.stage2_items(a.extra)
part = lambda kinds: IsoData([i for i in items if i["kind"] in kinds], True, 1.0)
ds = Mixed([part(("real",)), part(("conv", "conv_extra")), part(("neg",)), SegData(packs, ("train",), True, None, 3, 1.0)], [float(m) for m in a.mix.split(",")])
idx = ds.sampler(a.steps * a.bs, 5)
ld = torch.utils.data.DataLoader(ds, batch_size=a.bs, sampler=idx, num_workers=a.workers, collate_fn=collate, prefetch_factor=4, worker_init_fn=lambda i: torch.set_num_threads(1), drop_last=True)
opt = torch.optim.AdamW(stu.parameters(), lr=a.lr, weight_decay=0.02)
warm = 200; sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * min(1, s / a.steps)))))
t0 = time.time(); run = []
for s, (x, lo, hi, y) in enumerate(ld):
    x, lo, hi, y = x.to(dev), lo.to(dev), hi.to(dev), y.to(dev)
    stu.train(); m = stu.mel(x).unsqueeze(1)
    # SpecAugment on the student input: 1 time mask, 1 band mask
    if True:
        B, _, Fq, Tq = m.shape
        for i in range(B):
            if np.random.rand() < 0.5: t = np.random.randint(0, 12); t0_ = np.random.randint(0, Tq - t); m[i, :, :, t0_:t0_ + t] = 0
            if np.random.rand() < 0.5: f = np.random.randint(0, 8); f0 = np.random.randint(0, Fq - f); m[i, :, f0:f0 + f, :] = 0
    lg = stu.net(m)
    if a.hard_only: loss = F.cross_entropy(lg, y, label_smoothing=0.05)
    else:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): tl = teacher(x, lo, hi).float()
        kd = F.kl_div(F.log_softmax(lg / a.T, -1), F.softmax(tl / a.T, -1), reduction="batchmean") * a.T ** 2
        loss = a.alpha * kd + (1 - a.alpha) * F.cross_entropy(lg, y, label_smoothing=0.05)
    opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(stu.parameters(), 2.0); opt.step(); sched.step(); run.append(loss.item())
    if (s + 1) % 100 == 0: P_(f"step {s+1}/{a.steps} loss {np.mean(run[-100:]):.3f} {time.time()-t0:.0f}s")
torch.save(stu.state_dict(), os.path.join(OUT, "tiny.pt"))
R = evaluate.full_eval(stu, packs, a.name, os.path.join(OUT, "preds.npz")); R["args"] = vars(a); json.dump(R, open(os.path.join(OUT, "eval.json"), "w"), indent=1); P_(evaluate.brief(R)); P_("done")

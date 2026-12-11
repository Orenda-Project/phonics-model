"""v5: train 1/3/5 MB students together on all data; teacher = big model (soft 48-way outputs) + big verifier (soft p(correct)).
   python train_tiny5.py --teacher CKPT --enc xlsr --verifier VER.pt --name t5 --steps 8000"""
import os, sys, json, time, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v4lib import *
from data import *
from model import Listener
from tiny5 import *
from evalsets import NEAR_KEYS
import evalsets
ap = argparse.ArgumentParser()
ap.add_argument("--teacher", required=True); ap.add_argument("--enc", default="xlsr"); ap.add_argument("--verifier", required=True); ap.add_argument("--name", default="t5")
ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--bs", type=int, default=96); ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--workers", type=int, default=10)
ap.add_argument("--mix", default="0.12,0.06,0.04,0.78"); ap.add_argument("--T", type=float, default=2.0); ap.add_argument("--sizes", default="1mb,3mb,5mb"); ap.add_argument("--no-eval", action="store_true")
a = ap.parse_args()
OUT = os.path.join(os.environ.get("RUNS_ROOT", os.path.join(V4, "runs")), a.name); os.makedirs(OUT, exist_ok=True); log = open(os.path.join(OUT, "train.log"), "a")
def P_(*x):
    s = " ".join(str(i) for i in x); print(s, flush=True); log.write(s + "\n"); log.flush()
P_("args", vars(a)); torch.manual_seed(0); dev = "cuda"
packs = [Pack(os.path.join(V4, "work", n)) for n in ("so762", "cp")]
teacher = Listener(a.enc, pretrained=False, mask_p=0.0).to(dev); teacher.load_state_dict(torch.load(a.teacher, map_location="cpu")); teacher.eval()
for p in teacher.parameters(): p.requires_grad = False
# big verifier (same definition as verifier.py)
class Verif(nn.Module):
    def __init__(s, D=2048):
        super().__init__(); s.f = nn.Sequential(nn.Dropout(0.3), nn.Linear(D, 384), nn.GELU()); s.emb = nn.Embedding(47, 64)
        s.net = nn.Sequential(nn.Linear(384 + 64 + 5, 256), nn.GELU(), nn.Dropout(0.2), nn.Linear(256, 1))
    def forward(s, f, lg, k, mu, sd):
        lp = F.log_softmax(lg, -1); lpk = lp.gather(1, k[:, None]); mx = lp[:, :47].max(1, keepdim=True).values
        ex = torch.cat([lpk, mx, lpk - mx, lp[:, 47:48], (lp[:, :47] > lpk).float().sum(1, keepdim=True) / 47], 1)
        return s.net(torch.cat([s.f((f - mu) / sd), s.emb(k), ex], 1)).squeeze(1)
vk = torch.load(a.verifier, map_location="cpu"); vms = []
for st in vk["states"]: m = Verif().to(dev); m.load_state_dict(st); m.eval(); vms.append(m)
mu, sd = vk["mu"].to(dev), vk["sd"].to(dev)
NEARI = [[S2I[x] for x in NEAR_KEYS[s]] for s in SIDS]
class Stu(nn.Module):
    def __init__(self, cfg): super().__init__(); self.mel = LogMelTorch(); self.net = Tiny5(**cfg)
    def forward(self, x, lo=None, hi=None):
        with torch.autocast("cuda", enabled=False): return self.net(self.mel(x.float()).unsqueeze(1))
stus = {n: Stu(CFG[n]).to(dev) for n in a.sizes.split(",")}
opts = {n: torch.optim.AdamW(s.parameters(), lr=a.lr, weight_decay=0.02) for n, s in stus.items()}
warm = 200; scheds = {n: torch.optim.lr_scheduler.LambdaLR(o, lambda s: min(1, (s + 1) / warm) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * min(1, s / a.steps))))) for n, o in opts.items()}
items, n_extra = evalsets.stage2_items(os.path.join(R2, "voices", "manifest.jsonl"))
part = lambda kinds: IsoData([i for i in items if i["kind"] in kinds], True, 1.0)
ds = Mixed([part(("real",)), part(("conv", "conv_extra")), part(("neg",)), SegData(packs, ("train",), True, None, 3, 1.0)], [float(m) for m in a.mix.split(",")])
ld = torch.utils.data.DataLoader(ds, batch_size=a.bs, sampler=ds.sampler(a.steps * a.bs, 5), num_workers=a.workers, collate_fn=collate, prefetch_factor=4, worker_init_fn=lambda i: torch.set_num_threads(1), drop_last=True)
rng = np.random.default_rng(0); t0 = time.time(); run = {n: [] for n in stus}
for s, (x, lo, hi, y) in enumerate(ld):
    x, lo, hi, y = x.to(dev), lo.to(dev), hi.to(dev), y
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): tl, tf = teacher(x, lo, hi, return_feat=True)
    tl, tf = tl.float(), tf.float(); B = len(y); yn = y.numpy(); isneg = yn >= 47
    # two asks per clip: its own sound (random for negative clips) and a wrong one (near / teacher's top wrong / random)
    k1 = np.where(isneg, rng.integers(0, 47, B), yn)
    r = rng.random(B); nn_ = np.array([NEARI[v][rng.integers(len(NEARI[v]))] if v < 47 else rng.integers(0, 47) for v in yn]); rnd = (k1 + 1 + rng.integers(0, 46, B)) % 47
    tw = tl[:, :47].clone(); tw[torch.arange(B), torch.tensor(k1)] = -1e9; tw = tw.argmax(1).cpu().numpy()
    k2 = np.where(r < 0.5, nn_, np.where(r < 0.75, tw, rnd)); k2 = np.where(k2 == k1, rnd, k2)
    K = torch.tensor(np.concatenate([k1, k2]), device=dev); TF2, TL2 = torch.cat([tf, tf]), torch.cat([tl, tl])
    with torch.no_grad(): tp = torch.stack([torch.sigmoid(m(TF2, TL2, K, mu, sd)) for m in vms]).mean(0)
    hard = torch.tensor(np.concatenate([(~isneg).astype(np.float32), np.zeros(B, np.float32)]), device=dev)
    tgt = 0.7 * tp + 0.3 * hard
    soft = F.softmax(tl / a.T, -1); yd = y.to(dev)
    for n, st in stus.items():
        st.train(); m_ = st.mel(x).unsqueeze(1); Bq, _, Fq, Tq = m_.shape
        for i in range(Bq):
            if np.random.rand() < 0.5: t = np.random.randint(0, 12); t0_ = np.random.randint(0, Tq - t); m_[i, :, :, t0_:t0_ + t] = 0
            if np.random.rand() < 0.5: f = np.random.randint(0, 8); f0 = np.random.randint(0, Fq - f); m_[i, :, f0:f0 + f, :] = 0
        e = st.net.embed(m_); lg = st.net.classify(e)
        kd = F.kl_div(F.log_softmax(lg / a.T, -1), soft, reduction="batchmean") * a.T ** 2
        ce = F.cross_entropy(lg, yd, label_smoothing=0.05)
        vl = F.binary_cross_entropy_with_logits(st.net.verify(torch.cat([e, e]), torch.cat([lg, lg]).detach() if False else torch.cat([lg, lg]), K), tgt)
        loss = 0.7 * kd + 0.3 * ce + 1.0 * vl
        opts[n].zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(st.parameters(), 2.0); opts[n].step(); scheds[n].step(); run[n].append(loss.item())
    if (s + 1) % 100 == 0: P_(f"step {s+1}/{a.steps} " + " ".join(f"{n}:{np.mean(r[-100:]):.3f}" for n, r in run.items()) + f" {time.time()-t0:.0f}s")
    if (s + 1) % 2000 == 0:
        for n, st in stus.items(): torch.save(st.state_dict(), os.path.join(OUT, f"{n}.pt"))
for n, st in stus.items(): torch.save(st.state_dict(), os.path.join(OUT, f"{n}.pt"))
P_("training done")

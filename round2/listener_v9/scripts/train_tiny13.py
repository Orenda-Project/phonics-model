"""v11 = train_tiny10 + y flags from ds11 (1000+s pseudo-label, 2000+s same-voice muh negative asked as consonant s). Pseudo-label clips: hard label only when the teacher top-1 agrees, else distilled from the teacher alone; muh clips: target ~0, no KD toward the teacher (it often hears the consonant), CE -> NEG.
(v7: train 1/3/5 MB students (teacher = c5 + verifier, phone-mic degradation of the STUDENT input only) on the v6 data mixture; teacher = v6 big model (soft 48-way) + (optional) v6 verifier (soft p(correct)); without a verifier the teacher classifier p(asked sound) is the soft target.
   python train_tiny6.py --teacher CKPT --data hil,r2 --name NAME [--verifier VER.pt] --steps 8000"""
import collections, os, sys, json, time, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.dont_write_bytecode = True
HERE9 = os.path.dirname(os.path.abspath(__file__)); V9R = os.path.dirname(HERE9); V7S = os.path.join(os.path.dirname(V9R), "listener_v7", "scripts")
sys.path.insert(0, V7S); sys.path.insert(0, HERE9)
from lib6 import *
from data import *
from model import Listener
sys.path.insert(0, V4S)
from tiny5 import *
from evalsets import NEAR_KEYS
import ds12 as ds6   # v11: + pseudo-label VCTK cuts, same-voice muh negatives, child-voice resampling
ap = argparse.ArgumentParser()
ap.add_argument("--teacher", required=True); ap.add_argument("--enc", default="xlsr"); ap.add_argument("--verifier", default=""); ap.add_argument("--name", default="t6"); ap.add_argument("--data", default="hil")
ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--bs", type=int, default=96); ap.add_argument("--lr", type=float, default=2e-3); ap.add_argument("--workers", type=int, default=10)
ap.add_argument("--mix", default=""); ap.add_argument("--T", type=float, default=2.0); ap.add_argument("--sizes", default="1mb,3mb,5mb"); ap.add_argument("--no-eval", action="store_true"); ap.add_argument("--packs", default=""); ap.add_argument("--init", default=""); ap.add_argument("--start", type=int, default=0); ap.add_argument("--ckpt-every", type=int, default=500); ap.add_argument("--degrade", type=float, default=0.6); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--poswt", type=float, default=1.0); ap.add_argument("--hardneg", action="store_true"); ap.add_argument("--list", default="all"); ap.add_argument("--newmix", type=float, default=0.15)
ap.add_argument("--narrow", type=float, default=0.0)   # v8: prob. of an extra strong low-pass (1-3 kHz) on the STUDENT input only (teacher sees the clean clip)
a = ap.parse_args()
OUT = os.path.join(V9R, "runs", a.name); os.makedirs(OUT, exist_ok=True); log = open(os.path.join(OUT, "train.log"), "a")
def P_(*x):
    s = " ".join(str(i) for i in x); print(s, flush=True); log.write(s + "\n"); log.flush()
P_("args", vars(a)); torch.manual_seed(0); dev = "cuda"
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
vms = []
if a.verifier:
    vk = torch.load(a.verifier, map_location="cpu")
    for st in vk["states"]: m = Verif().to(dev); m.load_state_dict(st); m.eval(); vms.append(m)
    mu, sd = vk["mu"].to(dev), vk["sd"].to(dev)

# ---- phone-mic degradation on GPU (student input only; the teacher sees the clean window) ----
def degrade(x, lo, hi, g):
    B, T = x.shape; dv = x.device; out = x.clone(); ar = torch.arange(T, device=dv)[None]
    inside = ((ar >= lo[:, None]) & (ar < hi[:, None])).float(); n_in = inside.sum(1).clamp(min=1)
    def rms(v): return ((v ** 2 * inside).sum(1) / n_in).sqrt().clamp(min=1e-6)
    def U(a, b, n=B): return torch.rand(n, device=dv, generator=g) * (b - a) + a
    def P(p): return (torch.rand(B, device=dv, generator=g) < p)
    # 1 reverb (room): exponential-decay noise IR, FFT convolution
    m = P(0.25)
    if m.any():
        L = 4000; t = torch.arange(L, device=dv)[None] / 16000; rt = U(0.1, 0.6)[:, None]
        ir = torch.randn(B, L, device=dv, generator=g) * torch.exp(-6.9 * t / rt); ir[:, 0] = 1.0; ir = ir / ir.abs().sum(1, keepdim=True) * 4 * U(0.3, 1.0)[:, None]
        wet = torch.fft.irfft(torch.fft.rfft(out, T + L) * torch.fft.rfft(ir, T + L), T + L)[:, :T]; d = U(0.2, 0.8)[:, None]
        out = torch.where(m[:, None], out * (1 - d) + wet * d, out)
    # 2 band limit / phone mic roll-off (FFT mask with soft edges)
    m = P(0.7)
    F_ = torch.fft.rfft(out); fr = torch.fft.rfftfreq(T, 1 / 16000).to(dv)[None]
    lowc = U(40, 450)[:, None]; hic = torch.where(P(0.4), U(3200, 4200), U(5500, 7900))[:, None]
    mask = torch.sigmoid((fr - lowc) / (lowc * 0.15 + 5)) * torch.sigmoid((hic - fr) / (hic * 0.06 + 5))
    out = torch.where(m[:, None], torch.fft.irfft(F_ * mask, T), out)
    # 3 AGC / soft compression
    m = P(0.5); gg = U(1.0, 6.0)[:, None]; pk = out.abs().amax(1, keepdim=True).clamp(min=1e-6)
    out = torch.where(m[:, None], torch.tanh(gg * out / pk) / torch.tanh(gg) * pk, out)
    # 4 codec-like: mu-law quantisation (6-8 bit) on a subset
    m = P(0.3); q = (2 ** torch.randint(5, 8, (B,), device=dv, generator=g).float())[:, None]; pk = out.abs().amax(1, keepdim=True).clamp(min=1e-6); y = out / pk
    ml = torch.sign(y) * torch.log1p(255 * y.abs()) / np.log(256.0); ml = torch.round(ml * q) / q; y2 = torch.sign(ml) * (torch.exp(ml.abs() * np.log(256.0)) - 1) / 255
    out = torch.where(m[:, None], y2 * pk, out)
    # 5 noise: coloured, SNR 3-30 dB over the content; 1/3 get slow amplitude modulation (babble / traffic-like)
    m = P(0.75); w_ = torch.randn(B, T, device=dv, generator=g); Fw = torch.fft.rfft(w_); beta = U(0.0, 1.6)[:, None]
    nz = torch.fft.irfft(Fw / (torch.arange(Fw.shape[1], device=dv)[None] + 1.0) ** (beta / 2), T); nz = nz / nz.std(1, keepdim=True).clamp(min=1e-6)
    mod = P(0.33)[:, None].float(); am = 0.5 + 0.5 * torch.sin(2 * np.pi * U(0.5, 6)[:, None] * ar / 16000 + U(0, 6.28)[:, None]); nz = nz * (1 - mod + mod * (0.3 + am))
    snr = U(3, 30)[:, None]; out = torch.where(m[:, None], out + nz * rms(out)[:, None] * 10 ** (-snr / 20), out)
    # 6 rumble / handling thump (low-frequency burst)
    m = P(0.15); th = torch.sin(2 * np.pi * U(20, 80)[:, None] * ar / 16000) * torch.exp(-((ar - U(0, T)[:, None]) / 1500.0) ** 2) * rms(out)[:, None] * U(0.5, 3)[:, None]
    out = torch.where(m[:, None], out + th, out)
    # 7 random clipping
    m = P(0.1); out = torch.where(m[:, None], torch.clamp(out * U(2, 8)[:, None] / out.abs().amax(1, keepdim=True).clamp(min=1e-6), -1, 1), out)
    out = torch.nan_to_num(out); return out / (out.std(1, keepdim=True).clamp(min=1e-6))
gen = torch.Generator(device="cuda"); gen.manual_seed(a.seed + 1)

NEARI = [[S2I[x] for x in NEAR_KEYS[s]] for s in SIDS]
class Stu(nn.Module):
    def __init__(self, cfg): super().__init__(); self.mel = LogMelTorch(); self.net = Tiny5(**cfg)
    def forward(self, x, lo=None, hi=None):
        with torch.autocast("cuda", enabled=False): return self.net(self.mel(x.float()).unsqueeze(1))
stus = {n: Stu(CFG[n]).to(dev) for n in a.sizes.split(",")}
if a.init:
    for n_, st_ in stus.items(): st_.load_state_dict(torch.load(next(p for p in (os.path.join(V9R, "runs", a.init, n_ + ".pt"), os.path.join(V7, "runs", a.init, n_ + ".pt")) if os.path.exists(p)), map_location="cpu")); P_("init from", a.init, n_)
# 13: ANCHOR to a frozen run (ANCH_RUN, e.g. td5b): on positive CONSONANT clips the student keeps the anchor classification (KL) and own-sound verify output (BCE); weight ANCHW. Wrong-sound asks are NOT anchored.
ANCHW = float(os.environ.get("ANCHW", "0")); anch = None
if ANCHW > 0:
    anch = Stu(CFG["3mb"]).to(dev); anch.load_state_dict(torch.load(os.path.join(V9R, "runs", os.environ["ANCH_RUN"], "3mb.pt"), map_location="cpu")); anch.eval()
    for p_ in anch.parameters(): p_.requires_grad_(False)
    _SIDS = json.load(open(os.path.join(V7, "export", "sids.json"))); CONSM = np.array([str(x).startswith(("stop", "cons", "digraph", "extra")) for x in _SIDS] + [False] * 8); P_("anchor", os.environ["ANCH_RUN"], ANCHW, "consonant sids", int(CONSM.sum()))
opts = {n: torch.optim.AdamW(s.parameters(), lr=a.lr, weight_decay=0.02) for n, s in stus.items()}
warm = 200; scheds = {n: torch.optim.lr_scheduler.LambdaLR(o, lambda s: min(1, (s + 1) / warm) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * min(1, (s + a.start) / a.steps))))) for n, o in opts.items()}
ds = ds6.build(a.data, a.mix, P_, [p for p in a.packs.split(",") if p], a.list, a.newmix)
ld = torch.utils.data.DataLoader(ds, batch_size=a.bs, sampler=ds.sampler((a.steps - a.start) * a.bs, 5 + a.start), num_workers=a.workers, collate_fn=collate, prefetch_factor=4, worker_init_fn=lambda i: torch.set_num_threads(1), drop_last=True)
rng = np.random.default_rng(0); t0 = time.time(); run = {n: [] for n in stus}
TT = collections.defaultdict(float) if os.environ.get("PROFILE") else None; _t = time.time()
for s, (x, lo, hi, y) in enumerate(ld):
    if TT is not None: torch.cuda.synchronize(); TT["data"] += time.time() - _t; _t = time.time()
    x, lo, hi, y = x.to(dev), lo.to(dev), hi.to(dev), y
    xs = x.clone(); dm = torch.rand(len(x), device=dev, generator=gen) < a.degrade
    if dm.any(): xs[dm] = degrade(x[dm], lo[dm], hi[dm], gen)
    if a.narrow > 0:
        nm = torch.rand(len(x), device=dev, generator=gen) < a.narrow
        if nm.any():
            Tn = xs.shape[1]; Fn = torch.fft.rfft(xs[nm]); fr_ = torch.fft.rfftfreq(Tn, 1 / 16000).to(dev)[None]; hc = torch.rand(int(nm.sum()), 1, device=dev, generator=gen) * 2000 + 1000
            xs[nm] = torch.fft.irfft(Fn * torch.sigmoid((hc - fr_) / (hc * 0.06 + 5)), Tn)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): tl, tf = teacher(x, lo, hi, return_feat=True)
    if TT is not None: torch.cuda.synchronize(); TT["teacher"] += time.time() - _t; _t = time.time()
    tl, tf = tl.float(), tf.float(); B = len(y); yn = y.numpy().copy(); pl = (yn >= 1000) & (yn < 2000); muh = yn >= 2000; yn = np.where(pl, yn - 1000, np.where(muh, yn - 2000, yn))
    unsure = pl & (tl[:, :47].argmax(1).cpu().numpy() != yn); isneg = (yn >= 47) | muh; plc = pl & ~unsure
    # two asks per clip: its own sound (random for negative clips) and a wrong one (near / teacher's top wrong / random)
    k1 = np.where(isneg & ~muh, rng.integers(0, 47, B), yn)
    r = rng.random(B); nn_ = np.array([NEARI[v][rng.integers(len(NEARI[v]))] if v < 47 else rng.integers(0, 47) for v in yn]); rnd = (k1 + 1 + rng.integers(0, 46, B)) % 47
    tw = tl[:, :47].clone(); tw[torch.arange(B), torch.tensor(k1)] = -1e9; tw = tw.argmax(1).cpu().numpy()
    k2 = np.where(r < 0.5, nn_, np.where(r < 0.75, tw, rnd)); k2 = np.where(k2 == k1, rnd, k2)
    K = torch.tensor(np.concatenate([k1, k2]), device=dev); TF2, TL2 = torch.cat([tf, tf]), torch.cat([tl, tl])
    with torch.no_grad(): tp = torch.stack([torch.sigmoid(m(TF2, TL2, K, mu, sd)) for m in vms]).mean(0) if vms else F.softmax(TL2, -1).gather(1, K[:, None])[:, 0]
    hard = torch.tensor(np.concatenate([((~isneg) & ~unsure).astype(np.float32), np.zeros(B, np.float32)]), device=dev)
    wtp = torch.tensor(np.concatenate([np.where(unsure, 1.0, np.where(muh, 0.2, 0.7)), np.full(B, float(os.environ.get("WRONGTP", "0.7")))]), dtype=torch.float32, device=dev); whd = torch.tensor(np.concatenate([np.where(unsure | muh, 0.0, 0.3), np.full(B, 0.3)]), dtype=torch.float32, device=dev)
    tgt = wtp * tp + whd * hard
    if a.hardneg:   # 12-19 family se: EVERY negative clip (muh, added vowel, letter name, artefact) is wrong by hard label only: no distillation toward the teacher (it accepts 29-34% of them), both asks target 0
        negB = np.concatenate([isneg, isneg]); tgt = tgt * torch.tensor(~negB, dtype=torch.float32, device=dev); muh = muh | isneg
    kdw = torch.tensor(1.0 - muh.astype(np.float32), device=dev); cew = torch.tensor(1.0 - unsure.astype(np.float32), device=dev)
    soft = F.softmax(tl / a.T, -1); yd = torch.tensor(np.where(muh, 47, yn), device=dev)
    for n, st in stus.items():
        st.train(); m_ = st.mel(xs).unsqueeze(1); Bq, _, Fq, Tq = m_.shape
        ti = torch.arange(Tq, device=dev)[None]; fi = torch.arange(Fq, device=dev)[None]
        tw_ = torch.randint(0, 12, (Bq, 1), device=dev) * (torch.rand(Bq, 1, device=dev) < 0.5); ts_ = (torch.rand(Bq, 1, device=dev) * (Tq - tw_)).long()
        fw_ = torch.randint(0, 8, (Bq, 1), device=dev) * (torch.rand(Bq, 1, device=dev) < 0.5); fs_ = (torch.rand(Bq, 1, device=dev) * (Fq - fw_)).long()
        keep = ~(((ti >= ts_) & (ti < ts_ + tw_))[:, None, None, :]) & ~(((fi >= fs_) & (fi < fs_ + fw_))[:, None, :, None]); m_ = m_ * keep
        e = st.net.embed(m_); lg = st.net.classify(e)
        kd = (F.kl_div(F.log_softmax(lg / a.T, -1), soft, reduction="none").sum(1) * kdw).mean() * a.T ** 2
        ce = (F.cross_entropy(lg, yd, label_smoothing=0.05, reduction="none") * cew).sum() / cew.sum().clamp(min=1)
        vl = (F.binary_cross_entropy_with_logits(st.net.verify(torch.cat([e, e]), torch.cat([lg, lg]), K), tgt, reduction="none") * (1 + (a.poswt - 1) * hard)).mean() / (1 + (a.poswt - 1) * hard.mean())   # v10: weight asks about the clip own (correct) sound by poswt
        loss = 0.7 * kd + 0.3 * ce + 1.0 * vl
        if anch is not None:
            am = torch.tensor(((~isneg) & ~unsure & CONSM[np.clip(yn, 0, len(CONSM) - 1)]).astype(np.float32), device=dev)
            if am.sum() > 0:
                with torch.no_grad(): ae = anch.net.embed(m_); alg = anch.net.classify(ae); avp = torch.sigmoid(anch.net.verify(ae, alg, K[:B]))
                kla = (F.kl_div(F.log_softmax(lg, -1), F.softmax(alg, -1), reduction="none").sum(1) * am).sum() / am.sum()
                bca = (F.binary_cross_entropy_with_logits(st.net.verify(e, lg, K[:B]), avp, reduction="none") * am).sum() / am.sum()
                loss = loss + ANCHW * (kla + bca)
        opts[n].zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(st.parameters(), 2.0); opts[n].step(); scheds[n].step(); run[n].append(loss.item())
    if TT is not None:
        torch.cuda.synchronize(); TT["students"] += time.time() - _t; _t = time.time()
        if (s + 1) % 10 == 0: P_("PROFILE s/step", {k: round(v / (s + 1), 3) for k, v in TT.items()})
    if s % 500 == 0: P_(f"batch flags pl={int(pl.sum())} pl_trusted={int(plc.sum())} muh={int(muh.sum())}")
    if (s + 1) % 100 == 0: P_(f"step {s+1+a.start}/{a.steps} " + " ".join(f"{n}:{np.mean(r[-100:]):.3f}" for n, r in run.items()) + f" {time.time()-t0:.0f}s")
    if (s + 1) % a.ckpt_every == 0:
        for n, st in stus.items(): torch.save(st.state_dict(), os.path.join(OUT, f"{n}.pt"))
        open(os.path.join(OUT, "step.txt"), "w").write(str(s + 1 + a.start))
for n, st in stus.items(): torch.save(st.state_dict(), os.path.join(OUT, f"{n}.pt"))
P_("training done")

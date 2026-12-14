"""listener v8 BIG teacher: fine-tune the v6 c5 classifier (XLSR-300M) on everything v6 never saw (v7 mixture: early-literacy / L2-ARCTIC / NNCES phone cuts, approved Kaggle clips x8, letter-name negatives) with strong low-pass + length augmentation.
   Resumable (ckpt.pt every 500 steps), pauses while free memory < 40 GB, stops at the deadline or at --seg-end (the runner evals the snapshot and relaunches).
   INTERNAL ONLY: trained on CC BY-NC / licence-doubtful data (L2-ARCTIC, letter names, early-literacy); never ship.
   python -I train8.py NAME --total 6000 --seg-end 2000 [--init PATH] [--lr-enc 2e-5]"""
import os, sys, json, time, argparse, subprocess, datetime, numpy as np, torch, torch.nn as nn
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); V8 = os.path.dirname(HERE); R2 = os.path.dirname(V8); V7S = os.path.join(R2, "listener_v7", "scripts")
sys.path.insert(0, V7S); sys.path.insert(0, os.path.join(R2, "listener_v4", "scripts"))
os.environ.setdefault("PCREP", "8"); os.environ.setdefault("LONGP", "0.25")
from lib6 import *
import ds7
from data import collate
from model import Listener
ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--total", type=int, default=6000); ap.add_argument("--seg-end", type=int, default=0); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--init", default=os.path.join(V6, "runs", "c5_chk", "final.pt")); ap.add_argument("--lr-enc", type=float, default=2e-5); ap.add_argument("--smooth", type=float, default=0.1); ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--narrow", type=float, default=0.35); ap.add_argument("--data", default="hil,r2,r3,chk,pcoll,ln7"); ap.add_argument("--packs", default="work/nnces,work/l2arctic,work/elit"); ap.add_argument("--deadline", default="2026-12-15T11:00:00+05:00")
a = ap.parse_args(); OUT = os.path.join(V8, "runs", a.name); os.makedirs(OUT, exist_ok=True); log = open(os.path.join(V8, "logs", f"train_{a.name}.log"), "a"); DL = datetime.datetime.fromisoformat(a.deadline).timestamp()
STAT = os.path.join(V8, "logs", "overnight_status.log")
def P_(*x): s = " ".join(map(str, x)); print(s, flush=True); log.write(s + "\n"); log.flush()
def status(ev, **kv): open(STAT, "a").write(time.strftime("%Y-%m-%d %H:%M:%S") + f" {ev} " + " ".join(f"{k}={v}" for k, v in kv.items()) + "\n")
def avail(): return int(subprocess.check_output("free -g | awk '/^Mem/{print $7}'", shell=True).decode().strip())
def wait_mem(step):
    paused = False
    while avail() < 40 and time.time() < DL:
        if not paused: status("pause_low_mem", stage=a.name, step=step, avail_gb=avail()); paused = True
        time.sleep(60)
    if paused: status("resume", stage=a.name, step=step, avail_gb=avail())
P_("args", vars(a)); torch.manual_seed(a.seed); np.random.seed(a.seed)
V7 = os.path.join(R2, "listener_v7"); os.chdir(os.path.dirname(R2))
mx = ds7.build(a.data, "", P_, [os.path.join(V7, p) for p in a.packs.split(",") if p])
class Narrow(torch.utils.data.Dataset):   # strong low-pass (1-3 kHz) on a share of the training windows, so narrowband correct clips look normal
    def __init__(s, base, p): s.base, s.p = base, p
    def __len__(s): return len(s.base)
    def __getitem__(s, k):
        w, lo, hi, y = s.base[k]; r = np.random.default_rng((k * 31 + int(torch.randint(0, 2**31 - 1, (1,)))) % (2**63))
        if r.random() < s.p:
            x = w.numpy().astype(np.float32); F_ = np.fft.rfft(x); fr = np.fft.rfftfreq(len(x), 1 / 16000); hc = r.uniform(1000, 3000); x = np.fft.irfft(F_ / (1 + np.exp(-(hc - fr) / (hc * 0.06 + 5))) * 1.0, len(x)).astype(np.float32)   # soft edge
            w = torch.from_numpy(x)
        return w, lo, hi, y
    def sampler(s, n, seed=0): return s.base.sampler(n, seed)
ds = Narrow(mx, a.narrow)
model = Listener("xlsr", pretrained=False, mask_p=0.05).cuda(); model.enc.config.mask_time_prob = 0.05; model.enc.config.mask_time_length = 4; model.enc.config.apply_spec_augment = True; model.enc.config.layerdrop = 0.0; model.load_state_dict(torch.load(a.init, map_location="cpu")); dev = "cuda"
enc_p = [p for n, p in model.named_parameters() if n.startswith("enc.") and p.requires_grad]; hd_p = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
opt = torch.optim.AdamW([{"params": enc_p, "lr": a.lr_enc}, {"params": hd_p, "lr": 5e-4 * a.lr_enc / 2e-5}], weight_decay=0.01); steps = a.total; warm = max(1, int(.03 * steps)); start = 0
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * min(1, s / steps)))))
ck = os.path.join(OUT, "ckpt.pt")
if os.path.exists(ck):
    c = torch.load(ck, map_location="cpu"); model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); sched.load_state_dict(c["sched"]); start = c["step"]; P_("resumed at", start); del c
end = min(steps, a.seg_end) if a.seg_end else steps
if start >= end: P_("nothing to do", start, end); sys.exit(0)
idx = ds.sampler(steps * a.bs, 2 + a.seed)[start * a.bs:end * a.bs]
ld = torch.utils.data.DataLoader(ds, batch_size=a.bs, sampler=idx, num_workers=a.workers, collate_fn=collate, prefetch_factor=4, worker_init_fn=lambda i: torch.set_num_threads(1), drop_last=True)
def save(step, final=False):
    torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "step": step}, ck + ".tmp"); os.replace(ck + ".tmp", ck)
    torch.save(model.state_dict(), os.path.join(OUT, "final.pt" if final else f"snap_{step}.pt"))   # model-only snapshot for eval / export
wait_mem(start); model.train(); t0 = time.time(); run, acc = [], []; s = start
for x, lo, hi, y in ld:
    x, lo, hi, y = x.to(dev), lo.to(dev), hi.to(dev), y.to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16): lg = model(x, lo, hi)
    loss = nn.functional.cross_entropy(lg.float(), y, label_smoothing=a.smooth); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); s += 1
    run.append(loss.item()); acc.append((lg.argmax(-1) == y).float().mean().item())
    if s % 50 == 0: P_(f"step {s}/{steps} loss {np.mean(run[-50:]):.3f} acc {np.mean(acc[-50:]):.3f} {time.time()-t0:.0f}s ({(time.time()-t0)/(s-start):.2f} s/step)")
    if s % 500 == 0:
        save(s, final=False); status("ckpt", stage=a.name, step=s, s_per_step=round((time.time() - t0) / (s - start), 2)); wait_mem(s)
    if time.time() > DL: save(s, final=True); status("deadline_stop", stage=a.name, step=s); P_("deadline"); sys.exit(0)
save(s, final=True); P_("segment done", s); status("segment_done", stage=a.name, step=s)

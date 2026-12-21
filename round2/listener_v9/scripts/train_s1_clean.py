"""CLEAN stage 1 (12-21): fine-tune the xlsr encoder on cut phones from allow-listed packs only (Common Phone adult brackets + L2-ARCTIC; no speechocean762, no children, no round2/voices conversions).
Recipe of listener_v4/scripts/train.py stage 1 (CE, label smoothing 0.1, lr enc 4e-5 / head 1e-3, bs 48). Output listener_v9/runs/NAME/{final.pt, CLEAN_MANIFEST.json, step.txt}.
   python -I train_s1_clean.py --name s1clean --steps 1000"""
import os, sys, json, time, argparse, collections, numpy as np, torch, torch.nn as nn
sys.dont_write_bytecode = True
HERE9 = os.path.dirname(os.path.abspath(__file__)); V9R = os.path.dirname(HERE9); sys.path.insert(0, os.path.join(os.path.dirname(V9R), "listener_v7", "scripts")); sys.path.insert(0, HERE9)
from lib6 import *
from data import *
from model import Listener
import ds_clean as DC, allowlist as AL
ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--steps", type=int, default=1000); ap.add_argument("--bs", type=int, default=48); ap.add_argument("--lr-enc", type=float, default=4e-5); ap.add_argument("--lr-head", type=float, default=1e-3)
ap.add_argument("--workers", type=int, default=8); ap.add_argument("--smooth", type=float, default=0.1); ap.add_argument("--ckpt-every", type=int, default=250)
a = ap.parse_args(); OUT = os.path.join(V9R, "runs", a.name); os.makedirs(OUT, exist_ok=True); LOG = open(os.path.join(OUT, "train.log"), "a")
def P_(*x): s = " ".join(str(i) for i in x); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
P_("args", vars(a)); torch.manual_seed(0); np.random.seed(0); dev = "cuda"
pk = DC.packs(P_); ds1 = SegData(pk, ("train",), True, None, 1, 1.0)
for pi, i in ds1.items: AL.check(pk[pi].idx[i], "train_s1_clean")
counts = dict(collections.Counter(pk[pi].clean_source for pi, i in ds1.items)); P_("stage 1 items", len(ds1), counts, "speakers", len({pk[pi].idx[i]["spk"] for pi, i in ds1.items}))
AL.write_manifest(OUT, counts, {"kind": "stage1", "parents": [], "pretrained": "facebook/wav2vec2-xlsr-53-espeak-cv-ft", "args": vars(a)})
model = Listener("xlsr").to(dev); start = 0
enc_p = [p for n, p in model.named_parameters() if n.startswith("enc.") and p.requires_grad]; hd_p = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
opt = torch.optim.AdamW([{"params": enc_p, "lr": a.lr_enc}, {"params": hd_p, "lr": a.lr_head}], weight_decay=0.01); ck = os.path.join(OUT, "ckpt.pt")
if os.path.exists(ck): c = torch.load(ck, map_location="cpu", weights_only=False); model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); start = c["step"]; P_("RESUME from step", start)
warm = max(1, int(0.06 * a.steps)); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + start + 1) / warm) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * min(1, (s + start) / a.steps)))))
mx = Mixed([ds1], [1.0]); ld = torch.utils.data.DataLoader(mx, batch_size=a.bs, sampler=mx.sampler((a.steps - start) * a.bs, 1 + start), num_workers=a.workers, collate_fn=collate, prefetch_factor=4, worker_init_fn=lambda i: torch.set_num_threads(1), drop_last=True)
model.train(); t0 = time.time(); run, acc = [], []
for s, (x, lo, hi, y) in enumerate(ld):
    x, lo, hi, y = x.to(dev), lo.to(dev), hi.to(dev), y.to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16): lg = model(x, lo, hi)
    loss = nn.functional.cross_entropy(lg.float(), y, label_smoothing=a.smooth); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    run.append(loss.item()); acc.append((lg.argmax(-1) == y).float().mean().item())
    if (s + 1) % 50 == 0: P_(f"S1 step {s+1+start}/{a.steps} loss {np.mean(run[-50:]):.3f} acc {np.mean(acc[-50:]):.3f} {time.time()-t0:.0f}s")
    if (s + 1 + start) % a.ckpt_every == 0 and s + 1 + start < a.steps: torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": s + 1 + start}, ck + ".tmp"); os.replace(ck + ".tmp", ck)
torch.save(model.state_dict(), os.path.join(OUT, "final.pt"))
if os.path.exists(ck): os.remove(ck)
AL.seal(OUT, ["final.pt"]); open(os.path.join(OUT, "step.txt"), "w").write(str(a.steps)); P_("stage 1 done")

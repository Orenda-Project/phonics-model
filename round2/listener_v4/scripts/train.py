"""listener v4 trainer. stage 1: fine-tune the encoder on cut phones from many real speakers; stage 2: isolated clips (+ stage-1 replay).
   python train.py --enc hubert --name r1_hubert --s1-steps 1500 --s2-steps 600"""
import os, sys, json, time, argparse, numpy as np, torch, torch.nn as nn
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v4lib import *
from data import *
from model import Listener
import evalsets, evaluate
ap = argparse.ArgumentParser()
ap.add_argument("--enc", default="hubert"); ap.add_argument("--name", required=True)
ap.add_argument("--s1-steps", type=int, default=1500); ap.add_argument("--s2-steps", type=int, default=600); ap.add_argument("--bs", type=int, default=48)
ap.add_argument("--lr-enc", type=float, default=4e-5); ap.add_argument("--lr-head", type=float, default=1e-3); ap.add_argument("--workers", type=int, default=12)
ap.add_argument("--init", help="stage-1 checkpoint to start stage 2 from"); ap.add_argument("--packs", default="so762,cp")
ap.add_argument("--mix", default="0.30,0.12,0.10,0.48", help="stage 2: real iso, converted iso, negatives, stage-1 replay")
ap.add_argument("--s2-lr-enc", type=float, default=2e-5); ap.add_argument("--s1-strength", type=float, default=1.0); ap.add_argument("--extra", default=os.path.join(R2, "voices", "manifest.jsonl"))
ap.add_argument("--resume-s1", help="stage-1 checkpoint to continue stage 1 from"); ap.add_argument("--no-eval-s1", action="store_true"); ap.add_argument("--smooth", type=float, default=0.1); ap.add_argument("--conv-weight", type=float, default=0.25)
a = ap.parse_args()
OUT = os.path.join(os.environ.get("RUNS_ROOT", os.path.join(V4, "runs")), a.name); os.makedirs(OUT, exist_ok=True)
log = open(os.path.join(OUT, "train.log"), "a")
def P_(*x):
    s = " ".join(str(i) for i in x); print(s, flush=True); log.write(s + "\n"); log.flush()
P_("args", vars(a))
torch.manual_seed(0); np.random.seed(0)
packs = [Pack(os.path.join(V4, "work", n)) for n in a.packs.split(",")]
dev = "cuda"
model = Listener(a.enc).to(dev)

def run_stage(ds, steps, lr_enc, lr_head, tag, seed):
    enc_p = [p for n, p in model.named_parameters() if n.startswith("enc.") and p.requires_grad]
    hd_p = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": lr_enc}, {"params": hd_p, "lr": lr_head}], weight_decay=0.01)
    warm = max(1, int(0.06 * steps)); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * min(1, s / steps)))))
    idx = ds.sampler(steps * a.bs, seed)
    ld = torch.utils.data.DataLoader(ds, batch_size=a.bs, sampler=idx, num_workers=a.workers, collate_fn=collate, prefetch_factor=4, worker_init_fn=lambda i: torch.set_num_threads(1), drop_last=True)
    model.train(); t0 = time.time(); run = []; acc = []
    for s, (x, lo, hi, y) in enumerate(ld):
        x, lo, hi, y = x.to(dev), lo.to(dev), hi.to(dev), y.to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16): lg = model(x, lo, hi)
        loss = nn.functional.cross_entropy(lg.float(), y, label_smoothing=a.smooth)
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
        run.append(loss.item()); acc.append((lg.argmax(-1) == y).float().mean().item())
        if (s + 1) % 50 == 0: P_(f"{tag} step {s+1}/{steps} loss {np.mean(run[-50:]):.3f} acc {np.mean(acc[-50:]):.3f} {time.time()-t0:.0f}s gpu {torch.cuda.max_memory_allocated()/1e9:.1f}GB")
    return model

if not a.init:
    if a.resume_s1: model.load_state_dict(torch.load(a.resume_s1, map_location="cpu")); P_("resumed stage 1 from", a.resume_s1)
    ds1 = SegData(packs, ("train",), True, None, 1, a.s1_strength)
    P_("stage 1 items", len(ds1), "speakers", len({packs[pi].idx[i]["spk"] for pi, i in ds1.items}))
    run_stage(Mixed([ds1], [1.0]), a.s1_steps, a.lr_enc, a.lr_head, "S1", 1)
    torch.save(model.state_dict(), os.path.join(OUT, "stage1.pt"))
    if not a.no_eval_s1:
        R = evaluate.full_eval(model, packs, a.name + " stage1", os.path.join(OUT, "preds_s1.npz")); json.dump(R, open(os.path.join(OUT, "eval_s1.json"), "w"), indent=1); P_(evaluate.brief(R))
else:
    model.load_state_dict(torch.load(a.init, map_location="cpu")); P_("loaded", a.init)
if a.s2_steps > 0:
    items, n_extra = evalsets.stage2_items(a.extra, conv_weight=a.conv_weight)
    P_("stage 2 items", {k: sum(1 for i in items if i["kind"] == k) for k in ("real", "conv", "conv_extra", "neg")})
    part = lambda kinds: IsoData([i for i in items if i["kind"] in kinds], True, 1.0)
    ds_real, ds_conv, ds_neg = part(("real",)), part(("conv", "conv_extra")), part(("neg",))
    ds_replay = SegData(packs, ("train",), True, None, 2, a.s1_strength)
    mx = Mixed([ds_real, ds_conv, ds_neg, ds_replay], [float(m) for m in a.mix.split(",")])
    run_stage(mx, a.s2_steps, a.s2_lr_enc, a.lr_head * 0.5, "S2", 2)
    torch.save(model.state_dict(), os.path.join(OUT, "final.pt"))
    R = evaluate.full_eval(model, packs, a.name + " final", os.path.join(OUT, "preds_final.npz")); R["args"] = vars(a); json.dump(R, open(os.path.join(OUT, "eval_final.json"), "w"), indent=1); P_(evaluate.brief(R))
P_("done")

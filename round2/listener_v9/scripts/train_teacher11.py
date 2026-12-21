"""Family tf (12-19): FIX THE TEACHER. Fine-tunes the big v6 teacher (xlsr Listener, 48-way: 47 sounds + 'not a clean sound') so it REJECTS added-vowel / schwa ('muh') / letter-name / artefact clips (it accepts 29-34% of them on T2, and every student inherits that).
Data = ds11.build mixture (ds9 + PL + CHILD + MUH [+ AV]); shares from env PLMIX / CHILDMIX / MUHMIX / AVMIX (the queue sets them per stage). Labels: real sound -> its sound; negatives (y 47) and muh / added vowel (y >= 2000) -> class 47 (weight --negw);
pseudo-label cuts (y 1000+s) -> sound s only when the ORIGINAL teacher's top-1 agrees (else no CE). Anchor: KL(original teacher || new) on every non-negative clip (--kl) so the sounds it already knew stay put.
Then: verify11.py (new per-sound verifier, 3 seeds, with muh / added-vowel BAD rows on the NEW teacher's features) and a scorer package runs/NAME/teacher_NAME.pt (same layout as listener_v6/export/listener_v6.pt: score_t2.py NAME big runs/NAME/teacher_NAME.pt t2 p7).
Output: listener_v9/runs/NAME/{final.pt, verifier.pt, teacher_NAME.pt, step.txt}. step.txt is written LAST (= steps) so queue10 sees the stage finished only after verifier + package exist. Resumable: ckpt.pt every --ckpt-every steps.
   python -I train_teacher11.py --name tf1 --init c5_chk --steps 1500 [--smoke]"""
import os, sys, json, time, argparse, subprocess, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.dont_write_bytecode = True
HERE9 = os.path.dirname(os.path.abspath(__file__)); V9R = os.path.dirname(HERE9); R2_ = os.path.dirname(V9R); V7S = os.path.join(R2_, "listener_v7", "scripts")
sys.path.insert(0, V7S); sys.path.insert(0, HERE9)
from lib6 import *
from data import *
from model import Listener
import ds11
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--init", default="c5_chk"); ap.add_argument("--steps", type=int, default=1500); ap.add_argument("--bs", type=int, default=32); ap.add_argument("--lr-enc", type=float, default=1.5e-5); ap.add_argument("--lr-head", type=float, default=1e-4)
ap.add_argument("--workers", type=int, default=6); ap.add_argument("--data", default="hil,r2,r3,chk,pcoll,ln7"); ap.add_argument("--packs", default="work/nnces,work/l2arctic,work/elit"); ap.add_argument("--list", default="clean"); ap.add_argument("--newmix", type=float, default=0.15)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--kl", type=float, default=0.5); ap.add_argument("--negw", type=float, default=1.5); ap.add_argument("--smooth", type=float, default=0.1); ap.add_argument("--ckpt-every", type=int, default=250)
ap.add_argument("--verify-data", default="hil,r2,r3,chk"); ap.add_argument("--verify-args", default=""); ap.add_argument("--start", type=int, default=0); ap.add_argument("--sizes", default=""); ap.add_argument("--lr", default=""); ap.add_argument("--teacher", default=""); ap.add_argument("--verifier", default="")   # the last 5 are accepted and ignored (queue10 passes its common flags)
ap.add_argument("--poswt", default=""); ap.add_argument("--bsq", default=""); ap.add_argument("--narrow", default=""); ap.add_argument("--ckpt_every", default="")
a, _unknown = ap.parse_known_args()
OUT = os.path.join(V9R, "runs", a.name); os.makedirs(OUT, exist_ok=True); LOG = open(os.path.join(OUT, "train.log"), "a")
def P_(*x):
    s = " ".join(str(i) for i in x); print(s, flush=True); LOG.write(s + "\n"); LOG.flush()
P_("args", vars(a), "env shares", {k: os.environ.get(k) for k in ("PLMIX", "CHILDMIX", "MUHMIX", "AVMIX")}); dev = "cuda"; torch.manual_seed(a.seed); np.random.seed(a.seed)
def init_path(n):
    for p in (os.path.join(V9R, "runs", n, "final.pt"), os.path.join(V6, "runs", n, "final.pt")):
        if os.path.exists(p): return p
    raise SystemExit("no final.pt for init " + n)
done_train = os.path.exists(os.path.join(OUT, "final.pt")) and os.path.exists(os.path.join(OUT, "trained.flag"))
if not done_train:
    ref = Listener("xlsr", pretrained=False, mask_p=0.0).to(dev); ref.load_state_dict(torch.load(init_path(a.init), map_location="cpu")); ref.eval()
    for p in ref.parameters(): p.requires_grad = False
    model = Listener("xlsr").to(dev); model.load_state_dict(torch.load(init_path(a.init), map_location="cpu")); start = 0
    enc_p = [p for n, p in model.named_parameters() if n.startswith("enc.") and p.requires_grad]; hd_p = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
    opt = torch.optim.AdamW([{"params": enc_p, "lr": a.lr_enc}, {"params": hd_p, "lr": a.lr_head}], weight_decay=0.01)
    ck = os.path.join(OUT, "ckpt.pt")
    if os.path.exists(ck): c = torch.load(ck, map_location="cpu", weights_only=False); model.load_state_dict(c["model"]); opt.load_state_dict(c["opt"]); start = c["step"]; P_("RESUME from step", start)
    warm = max(1, int(.06 * a.steps)); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * min(1, (s + start) / a.steps)))))
    ds = ds11.build(a.data, "", P_, [p for p in a.packs.split(",") if p], a.list, a.newmix)
    if a.list == "clean":   # 12-21: the init must be a clean run too; the manifest is the proof the package builder asks for
        import allowlist as AL
        AL.require_clean_run(os.path.dirname(init_path(a.init))); AL.write_manifest(OUT, ds.clean_counts, {"kind": "teacher", "mix": ds.clean_mix, "parents": [os.path.dirname(init_path(a.init))], "args": vars(a)})
    ld = torch.utils.data.DataLoader(ds, batch_size=a.bs, sampler=ds.sampler((a.steps - start) * a.bs, 7 + start + a.seed), num_workers=a.workers, collate_fn=collate, prefetch_factor=4, worker_init_fn=lambda i: torch.set_num_threads(1), drop_last=True)
    model.train(); t0 = time.time(); run = []; acc = []; negacc = []
    for s, (x, lo, hi, y) in enumerate(ld):
        x, lo, hi = x.to(dev), lo.to(dev), hi.to(dev); yn = y.numpy().copy(); pl = (yn >= 1000) & (yn < 2000); muh = yn >= 2000
        yt = np.where(pl, yn - 1000, np.where(muh, 47, yn)); isneg = (yt >= 47)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16): rl = ref(x, lo, hi).float()
        unsure = pl & (rl[:, :47].argmax(1).cpu().numpy() != yt)                    # pseudo-label the ORIGINAL teacher does not confirm: no hard label
        w = torch.tensor(np.where(unsure, 0.0, np.where(isneg, a.negw, 1.0)), dtype=torch.float32, device=dev)
        with torch.autocast("cuda", dtype=torch.bfloat16): lg = model(x, lo, hi)
        lg = lg.float(); Y = torch.tensor(yt, device=dev)
        ce = (F.cross_entropy(lg, Y, label_smoothing=a.smooth, reduction="none") * w).sum() / w.sum().clamp(min=1)
        pos = torch.tensor(~isneg, dtype=torch.float32, device=dev); kl = (F.kl_div(F.log_softmax(lg, -1), F.softmax(rl, -1), reduction="none").sum(1) * pos).sum() / pos.sum().clamp(min=1)
        loss = ce + a.kl * kl; opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); run.append(loss.item())
        pr = lg.argmax(-1).cpu().numpy(); acc.append(float(((pr == yt) & ~unsure).sum() / max(1, (~unsure).sum()))); negacc.append(float((pr[isneg] == 47).mean()) if isneg.any() else np.nan)
        if (s + 1) % 50 == 0: P_(f"step {s+1+start}/{a.steps} loss {np.mean(run[-50:]):.3f} acc {np.mean(acc[-50:]):.3f} neg->NEG {np.nanmean(negacc[-50:]):.3f} {time.time()-t0:.0f}s")
        if (s + 1 + start) % a.ckpt_every == 0 and s + 1 + start < a.steps: torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": s + 1 + start}, ck + ".tmp"); os.replace(ck + ".tmp", ck)
    torch.save(model.state_dict(), os.path.join(OUT, "final.pt")); open(os.path.join(OUT, "trained.flag"), "w").write("1"); P_("teacher trained"); del model, ref, opt, ld, ds; torch.cuda.empty_cache()
    if os.path.exists(os.path.join(OUT, "ckpt.pt")): os.remove(os.path.join(OUT, "ckpt.pt"))
if os.environ.get("SKIP_VERIFY") == "1" and a.list == "clean":
    import allowlist as AL
    AL.seal(OUT, ["final.pt"])
if os.environ.get("SKIP_VERIFY") == "1": open(os.path.join(OUT, "step.txt"), "w").write(str(a.steps)); P_("training done (SKIP_VERIFY: intermediate stage, no verifier / package)"); sys.exit(0)   # 12-21 clean chain: c5clean is only an init
# ---- verifier on the NEW teacher + scorer package
env = dict(os.environ, HF_HUB_OFFLINE="1"); py = sys.executable
if not os.path.exists(os.path.join(OUT, "verifier.pt")):
    vs = "verify_clean.py" if a.list == "clean" else "verify11.py"   # 12-21: clean builds use the allow-list verifier rows
    P_(vs, "..."); rc = subprocess.call([py, "-I", os.path.join(HERE9, vs), a.name, "--data", a.verify_data, "--list", a.list] + a.verify_args.split(), env=env, stdout=LOG, stderr=subprocess.STDOUT)
    if rc != 0 or not os.path.exists(os.path.join(OUT, "verifier.pt")): raise SystemExit("verify11 failed rc=%s" % rc)
if not os.path.exists(os.path.join(OUT, f"teacher_{a.name}.pt")):
    from model import snapshot
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(snapshot("xlsr")).to_dict(); sd = torch.load(os.path.join(OUT, "final.pt"), map_location="cpu"); vk = torch.load(os.path.join(OUT, "verifier.pt"), map_location="cpu")
    pk = {"enc": "xlsr", "hf_config": cfg, "state": {k: v.half() for k, v in sd.items()}, "sids": SIDS, "t_honest": {}, "t_verifier": {}, "verifier": {"states": vk["states"], "mu": vk["mu"], "sd": vk["sd"]}, "version": "v11", "run": a.name}
    torch.save(pk, os.path.join(OUT, f"teacher_{a.name}.pt")); P_("package", f"teacher_{a.name}.pt")
if a.list == "clean":
    import allowlist as AL
    AL.seal(OUT, ["final.pt", "verifier.pt", f"teacher_{a.name}.pt"])
open(os.path.join(OUT, "step.txt"), "w").write(str(a.steps)); P_("training done (teacher + verifier + package)")

"""v6 stage 2: isolated real clips (new registry, speaker-disjoint) + hard negatives (letter names, added vowel, artefacts, two sounds) + stage-1 replay.
   python train6.py NAME --arm base|hil|hil_r2  [--steps 800]"""
import os, sys, json, time, argparse, subprocess, numpy as np, torch, torch.nn as nn
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib6 import *
from data import SegData, Pack, finish, collate, Mixed, fit_window
from model import Listener
ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--data", default="hil", help="comma list: hil (Hillenbrand), r2, r3 (unapproved web arms); empty = old real clips only"); ap.add_argument("--steps", type=int, default=800); ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--init", default=os.path.join(R2, "listener_v4", "v5", "runs", "s1_xlsr", "stage1.pt")); ap.add_argument("--mix", default="")
ap.add_argument("--lr-enc", type=float, default=2e-5); ap.add_argument("--smooth", type=float, default=0.1); ap.add_argument("--workers", type=int, default=12); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args(); OUT = os.path.join(V6, "runs", a.name); os.makedirs(OUT, exist_ok=True); log = open(os.path.join(OUT, "train.log"), "a")
def P_(*x): s = " ".join(map(str, x)); print(s, flush=True); log.write(s + "\n"); log.flush()
P_("args", vars(a)); torch.manual_seed(a.seed); np.random.seed(a.seed)
reg = [json.loads(l) for l in open(os.path.join(V6, "registry6.jsonl"))]; neg = [json.loads(l) for l in open(os.path.join(V6, "neg6.jsonl"))]
D = set(a.data.split(","))
use = lambda r: r["split"] == "train" and ((r["arm"] == "base" and (r["src"] != "hillenbrand" or "hil" in D)) or r["arm"] in D)
tr = [r for r in reg if use(r)]; cache = {}
def W(r):
    if r["path"] not in cache: cache[r["path"]] = load16(r["path"])
    return cache[r["path"]]
for r in tr: r["wave"] = W(r)
spk_n = {}
for r in tr: spk_n[r["spk"]] = spk_n.get(r["spk"], 0) + 1
web = [r for r in tr if r["src"] != "hillenbrand"]; hil = [r for r in tr if r["src"] == "hillenbrand"]
vow_pool = [r["wave"] for r in tr if r["sid"] in ("short-u", "r-er", "short-i", "short-e", "short-o", "schwa") and len(r["wave"]) < 0.9 * SR]
P_("train real clips web", len(web), "hillenbrand", len(hil), "speakers", len(spk_n), "vowel tails", len(vow_pool))
class Iso(torch.utils.data.Dataset):
    def __init__(self, items, kind="real"):
        self.items, self.kind = items, kind
        w = np.array([1.0 / np.sqrt(spk_n.get(i.get("spk"), 1)) if kind == "real" else 1.0 for i in items]); self.weights = w / w.sum()
    def __len__(self): return len(self.items)
    def rng(self, k): return np.random.default_rng((k * 7919 + int(torch.randint(0, 2**31 - 1, (1,)))) % (2**63))
    def __getitem__(self, k):
        it = self.items[k]; rng = self.rng(k)
        if self.kind == "real": x = it["wave"]; y = int(S2I[it["accept"][int(rng.integers(len(it["accept"]))) ]])
        elif self.kind == "static": x = it["wave"]; y = NEG
        else: x, y = self.dyn(it, rng), NEG
        x = prep(x) if rng.random() < 0.7 else x / (np.abs(x).max() + 1e-9) * 0.9
        w, lo, hi = finish(x, rng, True, 1.0); return torch.from_numpy(w), lo, hi, y
    def dyn(self, it, rng):   # artefact / added vowel / two sounds, built from a TRAIN real clip
        x = it["wave"]; r = rng.random()
        if r < 0.45 or (it["sid"] not in CONSONANT and r < 0.75): return artefact(x, list(ARTS)[int(rng.integers(len(ARTS)))], rng)
        if r < 0.80 and it["sid"] in CONSONANT and vow_pool: return added_vowel(x, vow_pool[int(rng.integers(len(vow_pool)))], rng)
        o = self.items[int(rng.integers(len(self.items)))]; return two_sounds(prep(x)[:int(.6 * SR)], prep(o["wave"])[:int(.6 * SR)], rng)
for r in neg:
    if r["split"] == "train": r["wave"] = load16(r["path"])
st = [r for r in neg if r["split"] == "train"]
packs = [Pack(os.path.join(R2, "listener_v4", "work", n)) for n in ("so762", "cp")]
ds_web, ds_hil, ds_st, ds_dyn = Iso(web), (Iso(hil) if hil else None), Iso(st, "static"), Iso(web + hil, "dyn")
ds_rep = SegData(packs, ("train",), True, None, 2, 1.0)
parts = [ds_web, ds_hil, ds_st, ds_dyn, ds_rep]; mix = [float(m) for m in (a.mix or ("0.22,0.14,0.08,0.14,0.42" if hil else "0.28,0,0.08,0.14,0.50")).split(",")]
keep = [i for i, p in enumerate(parts) if p is not None and mix[i] > 0]; mx = Mixed([parts[i] for i in keep], [mix[i] for i in keep]); P_("mix", [mix[i] for i in keep])
model = Listener("xlsr").cuda(); model.load_state_dict(torch.load(a.init, map_location="cpu")); dev = "cuda"
enc_p = [p for n, p in model.named_parameters() if n.startswith("enc.") and p.requires_grad]; hd_p = [p for n, p in model.named_parameters() if not n.startswith("enc.")]
opt = torch.optim.AdamW([{"params": enc_p, "lr": a.lr_enc}, {"params": hd_p, "lr": 5e-4}], weight_decay=0.01)
steps = a.steps; warm = max(1, int(.06 * steps)); sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * (0.02 + 0.98 * 0.5 * (1 + np.cos(np.pi * min(1, s / steps)))))
idx = mx.sampler(steps * a.bs, 2 + a.seed)
ld = torch.utils.data.DataLoader(mx, batch_size=a.bs, sampler=idx, num_workers=a.workers, collate_fn=collate, prefetch_factor=4, worker_init_fn=lambda i: torch.set_num_threads(1), drop_last=True)
model.train(); t0 = time.time(); run, acc = [], []
for s, (x, lo, hi, y) in enumerate(ld):
    x, lo, hi, y = x.to(dev), lo.to(dev), hi.to(dev), y.to(dev)
    with torch.autocast("cuda", dtype=torch.bfloat16): lg = model(x, lo, hi)
    loss = nn.functional.cross_entropy(lg.float(), y, label_smoothing=a.smooth); opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step()
    run.append(loss.item()); acc.append((lg.argmax(-1) == y).float().mean().item())
    if (s + 1) % 50 == 0: P_(f"step {s+1}/{steps} loss {np.mean(run[-50:]):.3f} acc {np.mean(acc[-50:]):.3f} {time.time()-t0:.0f}s")
torch.save(model.state_dict(), os.path.join(OUT, "final.pt")); P_("saved; scoring")
env = dict(os.environ, HF_HUB_OFFLINE="1"); py = sys.executable
subprocess.run([py, "-I", os.path.join(HERE, "predict6.py"), a.name, "big", os.path.join(OUT, "final.pt"), "xlsr"], env=env, check=True)
r = subprocess.run([py, "-I", os.path.join(HERE, "metrics6.py"), a.name, "p"], capture_output=True, text=True); P_(r.stdout, r.stderr[-500:]); P_("done")

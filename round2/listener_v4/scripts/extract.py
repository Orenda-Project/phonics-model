"""v5: run the frozen big model over augmented training clips and all evaluation sets; store pooled embedding + 48 logits for verifier training.
   python extract.py CKPT ENC OUTDIR [N_PHONES]"""
import os, sys, json, time, numpy as np, torch
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v4lib import *
from data import *
from model import Listener
import evalsets, evaluate
ck, enc, out = sys.argv[1:4]; NP = int(sys.argv[4]) if len(sys.argv) > 4 else 60000
os.makedirs(out, exist_ok=True); dev = "cuda"
model = Listener(enc, pretrained=False, mask_p=0.0).to(dev); model.load_state_dict(torch.load(ck, map_location="cpu")); model.eval()
packs = [Pack(os.path.join(V4, "work", n)) for n in ("so762", "cp")]

@torch.no_grad()
def run(waves_or_ds, n=None):
    global LAST_Y
    F_, L_, Y_ = [], [], []
    if isinstance(waves_or_ds, list):
        for i in range(0, len(waves_or_ds), 96):
            ws, lo, hi = zip(*[fit_window(x) for x in waves_or_ds[i:i + 96]]); x = torch.from_numpy(np.stack(ws)).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16): lg, f = model(x, torch.tensor(lo, device=dev), torch.tensor(hi, device=dev), return_feat=True)
            F_.append(f.float().cpu().half()); L_.append(lg.float().cpu().half())
    else:
        ld = torch.utils.data.DataLoader(waves_or_ds, batch_size=96, shuffle=False, num_workers=8, collate_fn=collate, worker_init_fn=lambda i: torch.set_num_threads(1))
        for x, lo, hi, y in ld:
            with torch.autocast("cuda", dtype=torch.bfloat16): lg, f = model(x.to(dev), lo.to(dev), hi.to(dev), return_feat=True)
            F_.append(f.float().cpu().half()); L_.append(lg.float().cpu().half()); Y_.append(y)
    LAST_Y = torch.cat(Y_).numpy() if Y_ else None
    return torch.cat(F_).numpy(), torch.cat(L_).numpy()

class Sub(torch.utils.data.Dataset):
    def __init__(self, ds, idx): self.ds, self.idx = ds, idx
    def __len__(self): return len(self.idx)
    def __getitem__(self, i): return self.ds[int(self.idx[i])]

class Synth(torch.utils.data.Dataset):
    """clips that are wrong for any sound or for the asked sound: noise, silence, babble (phones of many speakers glued), added-vowel (phone + long real tail)."""
    def __init__(self, packs, kinds, off=0): self.packs, self.kinds, self.off = packs, kinds, off
    def __len__(self): return len(self.kinds)
    def __getitem__(self, k):
        rng = np.random.default_rng(1000 + k + self.off); kind = self.kinds[k]; P = self.packs[int(rng.integers(len(self.packs)))]
        def phone(split="train"):
            while True:
                i = int(rng.integers(len(P.idx)))
                if P.idx[i]["split"] == split: return i
        if kind == "silence": x = coloured_noise(int(rng.uniform(.3, 1.0) * SR), rng) * 10 ** (-rng.uniform(0, 3)); y = 47
        elif kind == "noise": x = coloured_noise(int(rng.uniform(.3, 1.0) * SR), rng); y = 47
        elif kind == "babble":
            xs = []
            for _ in range(int(rng.integers(3, 7))):
                i = phone(); r = P.idx[i]; xs.append(make_segment(P.get(i), r["core_off"], r["core_len"], r["sid"], rng, "ctx"))
            x = np.concatenate(xs); y = 47
        else:   # added vowel: consonant core + 0.2 to 0.4 s of what really followed it
            while True:
                i = phone(); r = P.idx[i]
                if r["sid"] in STOPISH or r["sid"].startswith("cons") or r["sid"].startswith("digraph"): break
            seg = P.get(i); off, ln = r["core_off"], r["core_len"]; t = int(rng.uniform(.2, .4) * SR)
            x = np.concatenate([seg[off:off + ln], np.zeros(0, np.float32)])
            x = np.concatenate([fade(seg[off:off + ln], 80, 80), seg[off + ln:] if len(seg) > off + ln else np.zeros(0, np.float32)])
            x = np.concatenate([x, np.zeros(max(0, int(0.25 * SR) - len(x)), np.float32)]); y = S2I[r["sid"]]
            self.meta_sid = y
        x = x.astype(np.float32)
        if kind != "added_vowel" and rng.random() < 0.5: x = x[:int(rng.uniform(.3, 1.0) * SR)]
        w, lo, hi = finish(x, rng, True, 0.7)
        return torch.from_numpy(w), lo, hi, y
from augment import coloured_noise

res = {}; LAST_Y = None
def store(name, F_, L_, **kw):
    res[name] = dict(F=F_, L=L_, **kw); np.savez(os.path.join(out, f'part_{name}.npz'), F=F_, L=L_, **kw)
t0 = time.time()
# ---- evaluation sets (fixed)
S, items, near, ph = evaluate.get_sets(packs)
for k, v in S.items():
    if v: F_, L_ = run([w for _, w in v]); store("E_" + k, F_, L_, y=np.array([it["y"] for it, _ in v]), ids=np.array([it["id"] for it, _ in v]), voice=np.array([it["voice"] for it, _ in v]), method=np.array([it["method"] for it, _ in v]),
                                               intended=np.array([it.get("intended", it["y"]) for it, _ in v]))
for k, (ws, ys, meta) in ph.items():
    F_, L_ = run(ws); store("E_" + k, F_, L_, y=ys, spk=np.array([m["spk"] for m in meta]), grp=np.array([m["grp"] for m in meta]))
json.dump([n for n in near], open(os.path.join(out, "near.json"), "w"))
print("eval sets", time.time() - t0, flush=True)
# ---- training clips
ds1 = SegData(packs, ("train",), True, None, 11, 1.0)
rng = np.random.default_rng(5); idx = rng.choice(len(ds1), NP, p=ds1.weights)
F_, L_ = run(Sub(ds1, idx)); m = [ds1.meta(int(i)) for i in idx]
store("T_phone", F_, L_, y=np.array([S2I[r["sid"]] for r in m]), spk=np.array([r["spk"] for r in m]), grp=np.array([r["grp"] for r in m]))
print("phones", time.time() - t0, flush=True)
its, n_extra = evalsets.stage2_items(os.path.join(R2, "voices", "manifest.jsonl"))
for kind, reps in (("real", 40), ("conv", 5), ("conv_extra", 3), ("neg", 40)):
    sel = [i for i in its if i["kind"] == kind]
    if not sel: continue
    ds = IsoData(sel, True, 1.0, seed=7); idx = np.repeat(np.arange(len(sel)), reps)
    F_, L_ = run(Sub(ds, idx)); store("T_" + kind, F_, L_, y=np.array([sel[i]["y"] for i in idx]), ids=np.array([sel[i]["id"] for i in idx]))
    print(kind, len(idx), time.time() - t0, flush=True)
kinds = ["silence"] * 500 + ["noise"] * 1000 + ["babble"] * 3000 + ["added_vowel"] * 4000
F_, L_ = run(Synth(packs, kinds)); store("T_synth", F_, L_, kind=np.array(kinds), y=LAST_Y)
# val synth (separate seed range): reuse same class with offset
kv = ["silence"] * 100 + ["noise"] * 150 + ["babble"] * 500 + ["added_vowel"] * 600
F_, L_ = run(Synth(packs, kv, 500000)); store("V_synth", F_, L_, kind=np.array(kv), y=LAST_Y)
np.savez(os.path.join(out, "feats.npz"), **{f"{n}__{k}": v for n, d in res.items() for k, v in d.items()})
print("done", time.time() - t0)

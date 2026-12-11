"""listener v4 data: stage 1 (cut phones from real speech) and stage 2 (isolated clips), fixed 1.0 s window."""
import os, sys, json, glob, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v4lib import *
from augment import augment, tempo, coloured_noise
W = SR  # 1.0 s window
CONT = {"cons-w", "cons-y", "cons-f", "cons-s", "digraph-sh", "digraph-th-quiet", "cons-v", "cons-z", "digraph-th-voiced", "digraph-zh", "cons-h", "cons-m", "cons-n",
        "digraph-ng", "cons-l", "cons-r", "short-a", "short-e", "short-i", "short-o", "short-u", "short-oo", "long-a", "long-e", "long-i", "long-o", "long-oo", "aw-au",
        "oi-oy", "ow-ou", "r-ar", "r-or", "r-er", "r-ear", "r-air", "schwa", "r-ure"}
STOPISH = {"stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"}

def prep(y):
    """same as listener v3: peak 0.9, trim -40 dB from peak with 30 ms margin, >= 0.3 s, <= 2 s."""
    y = np.asarray(y, dtype=np.float32); y = y / (np.abs(y).max() + 1e-9) * 0.9
    hop = 160; n = len(y) // hop
    if n > 2:
        e = 20 * np.log10(np.sqrt((y[:n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9); idx = np.where(e > e.max() - 40)[0]
        y = y[max(0, idx[0] * hop - 480): min(len(y), (idx[-1] + 1) * hop + 480)]
    if len(y) < int(0.3 * SR): y = np.pad(y, (0, int(0.3 * SR) - len(y)))
    return y[:2 * SR].astype(np.float32)

def load16(path):
    import soundfile as sf, scipy.signal as ss
    from math import gcd
    y, sr = sf.read(path, dtype="float32", always_2d=True); y = y.mean(1)
    if sr != SR: g = gcd(SR, sr); y = ss.resample_poly(y, SR // g, sr // g).astype(np.float32)
    return y

def fit_window(x, rng=None, pad_noise=0.0):
    """x: raw 1-D float. Normalise (zero mean, unit variance over the content), crop to W around the loudest part, place in W (random offset if rng else centred).
    returns window [W] float32, lo, hi (content sample range)."""
    x = np.asarray(x, np.float32); x = x - x.mean(); x = x / (x.std() + 1e-7)
    if len(x) > W:
        hop = 160; n = len(x) // hop; e = (x[:n * hop].reshape(n, hop) ** 2).mean(1)
        k = np.convolve(e, np.ones(max(1, W // hop // 2)), "same").argmax() * hop + hop // 2
        s = int(np.clip(k - W // 2, 0, len(x) - W)); x = x[s:s + W]
    n = len(x); off = (W - n) // 2 if rng is None else int(rng.integers(0, W - n + 1))
    out = np.zeros(W, np.float32); out[off:off + n] = x
    return out, off, off + n

def fade(x, a, b):
    x = x.copy(); a = min(a, len(x) // 2); b = min(b, len(x) // 2)
    if a > 1: x[:a] *= 0.5 - 0.5 * np.cos(np.pi * np.arange(a) / a)
    if b > 1: x[-b:] *= 0.5 + 0.5 * np.cos(np.pi * np.arange(b) / b)
    return x

def make_segment(seg, off, ln, sid, rng, mode=None):
    """core phone (+ context) -> clip. mode None = random mix; 'iso' = neighbours cut and faded out; 'ctx' = 60 ms of real context each side."""
    c = seg[off:off + ln]; L = seg[:off]; R = seg[off + ln:]
    if mode is None:
        r = rng.random()
        mode = "iso" if r < 0.45 else ("isotail" if r < 0.65 and sid in STOPISH else ("ctxweak" if r < 0.85 else "ctx"))
        if mode == "isotail" and sid not in STOPISH: mode = "iso"
    if mode == "iso":
        x = fade(c, int(rng.uniform(.004, .02) * SR), int(rng.uniform(.004, .03) * SR))
        if sid in CONT and rng.random() < 0.55 and len(x) > 0.05 * SR:   # isolated sounds are held longer than they are inside words
            x = tempo(x, 1.0 / rng.uniform(1.3, 3.5))[: int(0.9 * SR)]
    elif mode == "isotail":
        t = int(rng.uniform(.04, .14) * SR); x = fade(np.concatenate([c, R[:t]]), int(rng.uniform(.004, .02) * SR), int(rng.uniform(.02, .06) * SR))
    elif mode == "ctxweak":
        n1, n2 = int(rng.uniform(0, .1) * SR), int(rng.uniform(0, .1) * SR); x = fade(np.concatenate([L[len(L) - n1:] if n1 else L[:0], c, R[:n2]]), int(.03 * SR), int(.03 * SR))
    elif mode == "ctx":
        x = np.concatenate([L[len(L) - int(.06 * SR):], c, R[:int(.06 * SR)]])
    else: raise ValueError(mode)
    return x

def finish(x, rng, train=True, strength=1.0):
    """augment (train) then place into the fixed window. returns tensor, lo, hi."""
    if train:
        if len(x) > 160: x = augment(x, rng, strength)
        if len(x) < 400: x = np.pad(x, (0, 400 - len(x)))
        if rng.random() < 0.45:    # leading / trailing silence with a little room noise, like an untrimmed phone clip
            rms = np.sqrt(np.mean(x ** 2)) + 1e-6
            a, b = int(rng.uniform(0, .35) * SR), int(rng.uniform(0, .3) * SR)
            nz = lambda n: coloured_noise(n, rng) * rms * 10 ** (-rng.uniform(18, 45) / 20) if n else np.zeros(0, np.float32)
            x = np.concatenate([nz(a), x, nz(b)]).astype(np.float32)
    w, lo, hi = fit_window(x, rng if train else None)
    return w, lo, hi

class SegData(torch.utils.data.Dataset):
    """stage 1: cut phones. split in train/val/test; per-epoch weighted draw done by the sampler."""
    def __init__(self, packs, splits, train=True, mode=None, seed=0, strength=1.0, child_boost=1.5):
        self.packs = packs; self.train, self.mode, self.seed, self.strength = train, mode, seed, strength
        self.items = [(pi, i) for pi, p in enumerate(packs) for i, r in enumerate(p.idx) if r["split"] in splits]
        import collections
        cnt = collections.Counter((packs[pi].idx[i]["src"], packs[pi].idx[i]["sid"]) for pi, i in self.items)
        self.weights = np.array([(1.0 / cnt[(packs[pi].idx[i]["src"], packs[pi].idx[i]["sid"])]) * (child_boost if packs[pi].idx[i]["grp"] == "child" else 1.0) for pi, i in self.items])
        self.weights /= self.weights.sum()
    def __len__(self): return len(self.items)
    def meta(self, k): pi, i = self.items[k]; return self.packs[pi].idx[i]
    def __getitem__(self, k):
        pi, i = self.items[k]; r = self.packs[pi].idx[i]
        rng = np.random.default_rng((self.seed * 1000003 + k * 7919 + int(torch.randint(0, 2**31 - 1, (1,)))) % (2**63)) if self.train else np.random.default_rng(k)
        x = make_segment(self.packs[pi].get(i), r["core_off"], r["core_len"], r["sid"], rng, self.mode)
        w, lo, hi = finish(x, rng, self.train, self.strength)
        return torch.from_numpy(w), lo, hi, S2I[r["sid"]]

class IsoData(torch.utils.data.Dataset):
    """stage 2: isolated clips (list of dicts: wave (16k, raw), y, weight)."""
    def __init__(self, items, train=True, strength=1.0, seed=0):
        self.items, self.train, self.strength, self.seed = items, train, strength, seed
        w = np.array([it["weight"] for it in items], float); self.weights = w / w.sum()
    def __len__(self): return len(self.items)
    def __getitem__(self, k):
        it = self.items[k]
        rng = np.random.default_rng((self.seed * 1000003 + k * 7919 + int(torch.randint(0, 2**31 - 1, (1,)))) % (2**63)) if self.train else np.random.default_rng(k)
        x = it["wave"]
        if self.train:
            x = prep(x) if rng.random() < 0.7 else x / (np.abs(x).max() + 1e-9) * 0.9
        else: x = prep(x)
        w, lo, hi = finish(x, rng, self.train, it.get("strength", self.strength))
        return torch.from_numpy(w), lo, hi, it["y"]

class Mixed(torch.utils.data.Dataset):
    """index space = concatenation; the sampler draws from sub-datasets by given mix probabilities."""
    def __init__(self, parts, mix):
        self.parts = parts; self.mix = np.array(mix, float) / sum(mix); self.off = np.cumsum([0] + [len(p) for p in parts])
    def __len__(self): return int(self.off[-1])
    def __getitem__(self, k):
        j = int(np.searchsorted(self.off, k, "right") - 1); return self.parts[j][int(k - self.off[j])]
    def sampler(self, n, seed=0):
        rng = np.random.default_rng(seed); idx = []
        for j, (p, m) in enumerate(zip(self.parts, self.mix)):
            c = rng.choice(len(p), size=int(round(n * m)), p=p.weights, replace=True); idx.append(c + self.off[j])
        idx = np.concatenate(idx); rng.shuffle(idx); return idx.tolist()

def collate(b):
    return torch.stack([x[0] for x in b]), torch.tensor([x[1] for x in b]), torch.tensor([x[2] for x in b]), torch.tensor([x[3] for x in b])

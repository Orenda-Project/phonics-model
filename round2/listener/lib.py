"""Round 2 listener: tables, heads, verification metrics. Classes 0..46 = sounds (inventory order), 47 = 'not a clean sound' (negatives)."""
import os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); D = os.path.join(HERE, "..", "data")
NEG = 47
def sids():
    return [l.split("\t")[0] for l in open(os.path.join(HERE, "..", "..", "inventory", "en.tsv")).read().splitlines()[1:]] if os.path.exists(os.path.join(HERE, "..", "..", "inventory", "en.tsv")) else json.load(open(os.path.join(HERE, "sids.json")))
SIDS = json.load(open(os.path.join(HERE, "sids.json")))
S2I = {s: i for i, s in enumerate(SIDS)}

def load_meta():
    sp = json.load(open(os.path.join(HERE, "splits.json")))["items"]
    info = {}
    for l in open(os.path.join(D, "manifest.jsonl")):
        r = json.loads(l); s = sp[r["id"]]
        info[r["id"]] = dict(label=S2I[r["sid"]], kind=r["kind"], role=s["role"], fold=s["fold"], lineage=s["lineage"], method=r["method"], voice=r["voice"], flags=r["n_drift_flags"])
    ex = os.environ.get("EXTRA_MANIFEST")   # second builder's converted voices (same schema + split marks): only its train-split rows, never T1/T2 lineages
    if ex:
        T1, T2S = json.load(open(os.path.join(HERE, "splits.json")))["t1_speakers"], json.load(open(os.path.join(HERE, "splits.json")))["t2_sounds"]
        for l in open(ex):
            r = json.loads(l)
            if r.get("split", "train") != "train": continue
            spk = r.get("src_speaker") or r["src_group"].split(":")[0]
            bad = spk in T1 or (spk == "rd_t001" and r["sid"] in T2S)
            r["path"] = r["path"] if os.path.isabs(r["path"]) else os.path.join(os.path.dirname(os.path.abspath(ex)), r["path"])
            info[r["id"]] = dict(label=S2I[r["sid"]], kind="converted", role="excl" if bad else "train", fold={"rd_r001": 0, "wh_p001": 1, "rd_t001": 2}.get(spk, 3), lineage=spk, method=r.get("method", "extra"), voice=r.get("voice", "extra"), flags=0, _path=r["path"])
    near = []
    for l in open(os.path.join(D, "negatives.jsonl")):
        r = json.loads(l); s = sp[r["id"]]
        if r["neg_type"] == "near_miss":
            near.append(dict(id=r["id"], src=r["source_clip_id"], intended=S2I[r["intended_sid"]], role=s["role"], fold=s["fold"], type="near_miss"))
        else:
            info[r["id"]] = dict(label=NEG, kind="neg", role=s["role"], fold=None, lineage=r["lineage"], method=r["neg_type"], voice="", intended=S2I[r["intended_sid"]], flags=0)
    return info, near

def load_emb(enc):
    E = np.load(os.path.join(HERE, f"emb_{enc}.npy"), mmap_mode="r")
    idx = json.load(open(os.path.join(HERE, f"emb_{enc}_index.json")))
    return E, idx

def feat(E, rows, layer):
    return np.asarray(E[rows][:, layer, :], dtype=np.float32)

class Head:
    def __init__(self, kind="lr", seed=0, epochs=80, dev="cuda"):
        self.kind, self.seed, self.epochs, self.dev = kind, seed, epochs, dev
    def fit(self, X, y, w=None):
        import torch, torch.nn as nn
        torch.manual_seed(self.seed)
        self.mu = X.mean(0, keepdims=True); self.sd = X.std(0, keepdims=True) + 1e-5
        Xt = torch.tensor((X - self.mu) / self.sd, device=self.dev); yt = torch.tensor(y, device=self.dev)
        d = X.shape[1]
        self.net = (nn.Linear(d, 48) if self.kind == "lr" else nn.Sequential(nn.Dropout(0.2), nn.Linear(d, 512), nn.GELU(), nn.Dropout(0.3), nn.Linear(512, 48))).to(self.dev)
        opt = torch.optim.AdamW(self.net.parameters(), lr=1e-3, weight_decay=1e-2 if self.kind == "mlp" else 1e-3)
        cw = None
        lossf = nn.CrossEntropyLoss(label_smoothing=0.05, weight=cw)
        n = len(Xt); g = torch.Generator(device="cpu").manual_seed(self.seed)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=self.epochs * ((n + 255) // 256))
        for ep in range(self.epochs):
            self.net.train()
            perm = torch.randperm(n, generator=g).to(self.dev)
            for i in range(0, n, 256):
                b = perm[i:i + 256]
                opt.zero_grad(); lossf(self.net(Xt[b]), yt[b]).backward(); opt.step(); sched.step()
        return self
    def proba(self, X):
        import torch
        self.net.eval()
        with torch.no_grad():
            return torch.softmax(self.net(torch.tensor((X - self.mu) / self.sd, device=self.dev)), -1).cpu().numpy()
    def state(self):
        return {"mu": self.mu, "sd": self.sd, "net": {k: v.cpu() for k, v in self.net.state_dict().items()}, "kind": self.kind}

def thr_for(wrong, x):
    """accept if score > t; t chosen so at most a fraction x of the wrong scores are accepted."""
    wrong = np.sort(np.asarray(wrong)); n = len(wrong)
    k = int(np.floor(x * n))            # at most k wrong accepted
    return float(wrong[n - k - 1]) if n - k - 1 >= 0 else -1.0

def ac_aw(correct, wrong, t):
    return float((np.asarray(correct) > t).mean()), float((np.asarray(wrong) > t).mean())

def boot(fn, n, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    v = [fn(rng.integers(0, n, n)) for _ in range(B)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

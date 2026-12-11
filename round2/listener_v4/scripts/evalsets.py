"""listener v4: build the fixed evaluation sets and compute metrics. Test sets (T1, T2, T3, held-out-speaker phones) are never trained on."""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v4lib import *
from data import prep, load16, fit_window, make_segment, W
D = os.path.join(R2, "data")
NEAR_KEYS = {  # partners that sound alike (from the sound-checker project, mapped to our ids)
 "short-a": ["short-e", "short-o", "short-u"], "short-e": ["short-a", "short-i", "long-a"], "short-i": ["short-e", "long-e", "short-oo"], "short-o": ["short-u", "aw-au", "short-a"],
 "short-u": ["short-o", "short-oo", "short-a"], "short-oo": ["long-oo", "short-u", "short-o"], "long-e": ["short-i", "long-a"], "long-oo": ["short-oo", "long-o"], "long-a": ["short-e", "long-i", "long-e"],
 "long-i": ["long-a", "oi-oy", "ow-ou"], "long-o": ["aw-au", "long-oo", "ow-ou"], "ow-ou": ["long-o", "long-i", "short-a"], "oi-oy": ["long-i", "aw-au"], "r-er": ["r-ar", "r-air", "short-u"],
 "r-ar": ["aw-au", "r-er", "short-o"], "aw-au": ["short-o", "long-o", "r-ar", "r-or"], "r-or": ["aw-au", "r-ar"], "r-air": ["r-er", "short-e", "r-ear"], "r-ear": ["r-air", "long-e"], "r-ure": ["r-or", "long-oo"],
 "schwa": ["short-u", "short-i", "short-oo"], "cons-m": ["cons-n", "digraph-ng"], "cons-n": ["cons-m", "digraph-ng", "cons-l"], "digraph-ng": ["cons-n", "cons-m"], "cons-s": ["digraph-sh", "cons-z", "digraph-th-quiet", "cons-f"],
 "digraph-sh": ["cons-s", "digraph-ch", "cons-f"], "cons-f": ["digraph-th-quiet", "cons-v", "cons-h"], "cons-v": ["digraph-th-voiced", "cons-f", "cons-w", "stop-b"], "cons-z": ["cons-s", "digraph-th-voiced", "cons-v"],
 "digraph-th-quiet": ["cons-f", "digraph-th-voiced", "cons-s"], "digraph-th-voiced": ["digraph-th-quiet", "cons-v", "stop-d", "cons-z"], "cons-l": ["cons-r", "cons-w", "cons-n"], "cons-r": ["cons-w", "cons-l", "r-er"],
 "cons-h": ["cons-f", "stop-ck"], "stop-b": ["stop-p", "stop-d", "cons-v"], "stop-p": ["stop-b", "stop-t", "stop-ck"], "stop-t": ["stop-d", "stop-ck", "stop-p"], "stop-d": ["stop-t", "stop-b", "stop-g", "digraph-th-voiced"],
 "stop-ck": ["stop-g", "stop-t", "stop-p"], "stop-g": ["stop-ck", "stop-d"], "digraph-ch": ["digraph-sh", "stop-j", "stop-t"], "stop-j": ["digraph-ch", "cons-y", "stop-g", "stop-d"], "cons-w": ["cons-v", "cons-r", "long-oo"],
 "cons-y": ["stop-j", "long-e", "short-i"], "extra-qu": ["stop-ck", "cons-w", "extra-x"], "extra-x": ["stop-ck", "cons-s", "extra-qu"], "digraph-zh": ["digraph-sh", "cons-z", "stop-j"]}
assert set(NEAR_KEYS) == set(SIDS), set(SIDS) ^ set(NEAR_KEYS)
def near_of(sid, rng): return NEAR_KEYS[sid][rng.integers(len(NEAR_KEYS[sid]))] if rng.random() < 0.8 else SIDS[rng.integers(47)]

def read_meta():
    sp = json.load(open(os.path.join(R2, "listener", "splits.json")))["items"]; items = {}
    for l in open(os.path.join(D, "manifest.jsonl")):
        r = json.loads(l); s = sp[r["id"]]
        items[r["id"]] = dict(id=r["id"], path=os.path.join(D, r["path"]), y=S2I[r["sid"]], kind=r["kind"], role=s["role"], fold=s["fold"], lineage=s["lineage"], method=r["method"],
                              voice=r["voice"], flags=r.get("n_drift_flags", 0) or 0, dur=r.get("duration"))
    near = []
    for l in open(os.path.join(D, "negatives.jsonl")):
        r = json.loads(l); s = sp[r["id"]]
        if r["neg_type"] == "near_miss": near.append(dict(id=r["id"], src=r["source_clip_id"], intended=S2I[r["intended_sid"]], role=s["role"], fold=s["fold"]))
        else: items[r["id"]] = dict(id=r["id"], path=os.path.join(D, r["path"]), y=NEG, kind="neg", role=s["role"], fold=None, lineage=r["lineage"], method=r["neg_type"], voice="", intended=S2I[r["intended_sid"]], flags=0)
    return items, near

VAL_SPK = {"wh_n001", "wh_n002", "wh_w001", "wh_w002", "wh_w003", "wh_w004", "wh_w005", "wh_g001"}   # speakers of the VAL fold
VAL_FOLD = 3   # real isolated clips of the small website speakers: held out of stage 2, used only for thresholds and model choice
def stage2_items(extra_manifest=None, conv_weight=0.25, real_weight=1.0, neg_weight=0.6):
    items, near = read_meta(); out = []; cache = {}
    def w(it): 
        if it["id"] not in cache: cache[it["id"]] = load16(it["path"])
        return cache[it["id"]]
    for it in items.values():
        if it["role"] != "train": continue
        if it["kind"] == "real" and it["fold"] != VAL_FOLD: out.append(dict(wave=w(it), y=it["y"], weight=real_weight, kind="real", id=it["id"]))
        elif it["kind"] == "converted" and it["fold"] != VAL_FOLD and it["flags"] == 0: out.append(dict(wave=w(it), y=it["y"], weight=conv_weight, kind="conv", id=it["id"]))
        elif it["kind"] == "neg": out.append(dict(wave=w(it), y=NEG, weight=neg_weight, kind="neg", id=it["id"]))
    n_extra = 0
    if extra_manifest and os.path.exists(extra_manifest):
        T1, T2S = json.load(open(os.path.join(R2, "listener", "splits.json")))["t1_speakers"], json.load(open(os.path.join(R2, "listener", "splits.json")))["t2_sounds"]
        base = os.path.dirname(os.path.abspath(extra_manifest))
        for l in open(extra_manifest):
            r = json.loads(l)
            if r.get("split", "train") != "train" or r.get("quality_pass") is False or r.get("qc_pass") is False or r.get("pass") is False: continue
            spk = r.get("src_speaker") or r["src_group"].split(":")[0]
            if spk in T1 or (spk == "rd_t001" and r["sid"] in T2S): continue
            if spk in VAL_SPK: continue   # v5: converted from a validation-fold speaker = leak into the validation set
            p = r["path"] if os.path.isabs(r["path"]) else os.path.join(base, r["path"])
            try: out.append(dict(wave=load16(p), y=S2I[r["sid"]], weight=conv_weight * 0.5, kind="conv_extra", id=r["id"])); n_extra += 1
            except Exception as e: pass
    return out, n_extra

def eval_clips():
    """returns dict name -> list of (id, wave prepped, y, extra) for T1, T2, T2conv, T3neg, VALreal, VALneg + near-miss lists with source ids."""
    items, near = read_meta(); S = {k: [] for k in ["T1", "T2", "T2conv", "T3neg", "VALreal", "VALneg"]}
    cache = {}
    for it in items.values():
        w = lambda: prep(load16(it["path"]))
        if it["role"] == "T1": S["T1"].append((it, w()))
        elif it["role"] == "T2": S["T2"].append((it, w()))
        elif it["role"] == "T2conv": S["T2conv"].append((it, w()))
        elif it["role"] == "T3" and it["kind"] == "neg": S["T3neg"].append((it, w()))
        elif it["role"] == "val" and it["kind"] == "neg": S["VALneg"].append((it, w()))
        elif it["role"] == "train" and it["kind"] == "real" and it["fold"] == VAL_FOLD: S["VALreal"].append((it, w()))
    return S, items, near

@torch.no_grad()
def predict(model, waves, bs=128, dev="cuda"):
    """waves: list of raw 1-D arrays (already prepped). returns probs [N, 48]."""
    model.eval(); P = []
    for i in range(0, len(waves), bs):
        ws, lo, hi = zip(*[fit_window(x) for x in waves[i:i + bs]])
        x = torch.from_numpy(np.stack(ws)).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lg = model(x, torch.tensor(lo, device=dev), torch.tensor(hi, device=dev))
        P.append(torch.softmax(lg.float(), -1).cpu().numpy())
    return np.concatenate(P)

def phone_eval_set(packs, split, mode="iso", n=6000, seed=0, groups=None):
    """held-out-speaker cut phones as test clips. returns waves, y, meta list."""
    rng = np.random.default_rng(seed); cand = [(pi, i) for pi, p in enumerate(packs) for i, r in enumerate(p.idx) if r["split"] == split and (groups is None or r["grp"] in groups)]
    rng.shuffle(cand)
    # keep per-sound balance: round-robin by sid up to n
    by = {}
    for pi, i in cand: by.setdefault(packs[pi].idx[i]["sid"], []).append((pi, i))
    sel = []; k = 0
    while len(sel) < n and any(by.values()):
        for s in list(by):
            if by[s]: sel.append(by[s].pop())
        k += 1
    waves, ys, meta = [], [], []
    for pi, i in sel:
        r = packs[pi].idx[i]; g = np.random.default_rng(i)
        waves.append(make_segment(packs[pi].get(i), r["core_off"], r["core_len"], r["sid"], g, mode)); ys.append(S2I[r["sid"]]); meta.append(r)
    waves = [prep(x) if len(x) > 160 else np.pad(x, (0, 400)) for x in waves]
    return waves, np.array(ys), meta

def wthr(scores, weights, x):
    """accept if score > t; smallest t so that weighted accepted fraction of wrong scores <= x."""
    o = np.argsort(-scores); s = scores[o]; cw = np.cumsum(weights[o]) / weights.sum()
    k = np.searchsorted(cw, x, side="right")   # k wrong items may be accepted
    return float(s[k]) if k < len(s) else -1.0
def boot(fn, n, B=500, seed=0):
    rng = np.random.default_rng(seed); v = [fn(rng.integers(0, n, n)) for _ in range(B)]; return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
def topk(P, y):
    o = np.argsort(-P[:, :47], 1); return o[:, 0] == y, (o[:, :3] == y[:, None]).any(1)

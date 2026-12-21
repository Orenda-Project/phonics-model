"""v9 = v7 + new adult isolated positives (work/v9_pos.jsonl, tier clean|all), WRONG vc_aug takes as static negatives, map-judged vowel-carrying m/n/sh/l/y registry clips cut or dropped, and a clean-licence filter.
v7 = v6 training mixture + optional extra stage-1 packs (children, NNCES) (shared by train6-style scripts): real isolated clips + hard negatives + stage-1 replay."""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib6 import *
V7=os.path.join(os.path.dirname(V6),"listener_v7")
from data import SegData, Pack, finish, collate, Mixed, fit_window
LONGP = float(os.environ.get("LONGP", "0"))
V9 = os.path.join(os.path.dirname(V6), "listener_v9"); RESTRICTED_SRC = {"readingcraft", "human_teacher"}
def build(data, mix_s="", log=print, extra_packs=(), lst="all", newmix=0.15):
    if lst == "clean":   # 12-21 CLEAN RETRAIN: the old 'clean' filter left ln7 negatives, pcoll, Hillenbrand, Chaski, speechocean762 children and NNCES in. A clean build now has ONE path: ds_clean (allow-list enforced, raises on anything else)
        import ds_clean; return ds_clean.build(data, mix_s, log, extra_packs, lst, newmix)
    if lst != "all": raise ValueError("--list must be 'all' (INTERNAL research only, never release) or 'clean'")
    log("WARNING: --list all = INTERNAL ONLY mixture (child speech, unclear-licence and rights-reserved clips). Never publish a model trained from it.")
    D = set(data.split(","))
    clean = False
    reg = [json.loads(l) for l in open(os.path.join(V6, "registry6.jsonl"))]; neg = [json.loads(l) for l in open(os.path.join(V6, "neg6.jsonl"))]
    if "pcoll" in D: reg += [json.loads(l) for l in open(os.path.join(V7, "work", "registry7_extra.jsonl"))] * int(os.environ.get("PCREP", "4"))   # owner-approved single-voice positives, repeated x4, augmented in finish()
    if "ln7" in D: neg += [json.loads(l) for l in open(os.path.join(V7, "work", "neg7_extra.jsonl"))]   # Hindi-speaker letter names; train speakers only are used below
    fix = json.load(open(os.path.join(V9, "work", "v9_regfix.json"))); nfix = [0, 0]
    def fixed(r):
        f = fix.get(r["id"])
        if f is None: return r
        if f["action"] == "drop": nfix[0] += 1; return None
        nfix[1] += 1; r = dict(r); r["path"] = f["path"]; return r
    reg = [x for x in (fixed(r) for r in reg) if x is not None]; log("vowel fix: dropped", nfix[0], "cut", nfix[1])
    if clean:   # clean licence list: no ReadingCraft / teacher clips, no web-harvest arms of unverified licence, no phoneme collection, no Hindi letter names
        reg = [r for r in reg if r["src"] not in RESTRICTED_SRC and r["arm"] not in ("pcoll", "r2", "r3") and r["src"] != "web_polyu"]
    use = lambda r: r["split"] == "train" and ((r["arm"] == "base" and (r["src"] != "hillenbrand" or "hil" in D)) or r["arm"] in D)
    tr = [r for r in reg if use(r)]; cache = {}
    def W(r):
        if r["path"] not in cache: cache[r["path"]] = load16(r["path"])
        return cache[r["path"]]
    for r in tr: r["wave"] = W(r)
    spk_n = {}
    for r in tr: spk_n[r["spk"]] = spk_n.get(r["spk"], 0) + 1
    web = [r for r in tr if r["src"] != "hillenbrand"]; hil = [r for r in tr if r["src"] == "hillenbrand"]
    new = [json.loads(l) for l in open(os.path.join(V9, "work", "v9_pos.jsonl"))]
    new = [r for r in new if (r["tier"] == "clean" or not clean)]
    for r in new: r["wave"] = W(r); r["spk"] = r["spk"]; spk_n[r["spk"]] = spk_n.get(r["spk"], 0) + 1
    nneg = [json.loads(l) for l in open(os.path.join(V9, "work", "v9_neg.jsonl"))]
    nneg = [r for r in nneg if (r["tier"] == "clean" or not clean)]
    log("v9 new positives", len(new), "clean tier" if clean else "all tiers", "new negatives", len(nneg))
    vow_pool = [r["wave"] for r in tr if r["sid"] in ("short-u", "r-er", "short-i", "short-e", "short-o", "schwa") and len(r["wave"]) < 0.9 * SR]
    log("train real clips web", len(web), "hillenbrand", len(hil), "speakers", len(spk_n), "vowel tails", len(vow_pool))
    class Iso(torch.utils.data.Dataset):
        def __init__(self, items, kind="real"):
            self.items, self.kind = items, kind
            w = np.array([1.0 / np.sqrt(spk_n.get(i.get("spk"), 1)) if kind == "real" else 1.0 for i in items]); self.weights = w / w.sum()
        def __len__(self): return len(self.items)
        def rng(self, k): return np.random.default_rng((k * 7919 + int(torch.randint(0, 2**31 - 1, (1,)))) % (2**63))
        def __getitem__(self, k):
            it = self.items[k]; rng = self.rng(k)
            if self.kind == "real":
                x = it["wave"]; y = int(S2I[it["accept"][int(rng.integers(len(it["accept"]))) ]])
                if LONGP > 0 and rng.random() < LONGP: x = np.concatenate([x, (rng.standard_normal(int(rng.uniform(.15, .5) * SR)) * 0.003).astype(np.float32), x])   # v8 length augmentation: the sound said twice with a gap (label unchanged)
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
    for r in nneg: r["wave"] = load16(r["path"])
    st = [r for r in neg if r["split"] == "train"] + nneg
    xp = [p for p in extra_packs if not (clean and os.path.basename(p) in ("l2arctic", "elit"))]; log("extra packs", xp)
    packs = [Pack(os.path.join(R2, "listener_v4", "work", n)) for n in ("so762", "cp")] + [Pack(p) for p in xp]
    ds_web, ds_hil, ds_st, ds_dyn, ds_new = Iso(web), (Iso(hil) if hil else None), Iso(st, "static"), Iso(web + hil + [r for r in new if r["sid"] not in CONSONANT or r.get("vowel_fix") in (None, "untouched", "keep", "cut", "keep_via_source")], "dyn"), Iso(new)
    ds_rep = SegData(packs, ("train",), True, None, 2, 1.0)
    parts = [ds_web, ds_hil, ds_st, ds_dyn, ds_rep, ds_new]; base = [float(m) for m in (mix_s or ("0.22,0.14,0.08,0.14,0.42" if hil else "0.28,0,0.08,0.14,0.50")).split(",")]
    mix = [m * (1 - newmix) for m in base] + [newmix]
    keep = [i for i, p in enumerate(parts) if p is not None and mix[i] > 0]; mx = Mixed([parts[i] for i in keep], [mix[i] for i in keep]); log("mix", [mix[i] for i in keep])

    return mx

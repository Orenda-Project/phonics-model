"""v11 data = ds9 mixture + three extra parts built from the machine-passed VCTK cuts that were never approved or trained on (vctk_cuts/work/cut3/cand_wavs, TRAIN speakers only: the same 60 speakers as the approved cuts; none is a T2 / val / test speaker).
  PL    pseudo-label positives: label = the cut's intended sound, but the trainer only trusts it when the teacher's top-1 agrees; otherwise the clip is distilled from the teacher alone (no hard label).   y = 1000 + sound
  MUH   same-voice 'muh': a consonant cut of speaker S + a schwa / short-u cut of the SAME speaker S, asked as the consonant -> wrong (NEG).   y = 2000 + consonant
  CHILD the PL cuts with pitch AND formants raised by resampling (factor 1.15-1.45, duration shrinks by the same factor), to stand in for child voices.   y = 1000 + sound
Waves are read from disk per item (no 40k-clip cache in RAM: the box is memory-tight).  Defaults live here; queue10.py is untouched.
  ds11.build(data, mix_s, log, extra_packs, lst, newmix) -> Mixed   (shares: env PLMIX / MUHMIX / CHILDMIX, default 0.12 / 0.05 / 0.08 of all draws)"""
import os, sys, json, glob, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds9
from ds9 import *
from math import gcd
import scipy.signal as ss
R2 = os.path.dirname(V6)
CUT3 = os.path.join(R2, "vctk_cuts", "work", "cut3"); WAVS = CUT3 + "/cand_wavs"
PLMIX, MUHMIX, CHILDMIX, AVMIX, AVCMIX = (float(os.environ.get(k, d)) for k, d in (("PLMIX", "0.12"), ("MUHMIX", "0.05"), ("CHILDMIX", "0.08"), ("AVMIX", "0"), ("AVCMIX", "0")))   # AVMIX (12-19): cross-voice added vowel share; 0 = off (pd1/pd2 unchanged)
VOW = ("schwa", "short-u")

def unused_cuts(log=print):
    appr = set()
    for l in open(os.path.join(R2, "vctk_cuts", "manifest_approved.jsonl")):
        m = json.loads(l); appr.add((m["utterance"].replace(".wav", ""), round(float(m["start"]), 3), m["sound"]))
    seen, out = 0, []
    for f in sorted(glob.glob(CUT3 + "/cands_*.jsonl")):
        for l in open(f):
            c = json.loads(l); seen += 1
            if not c["checks"]["pass"] or c["sound"] not in S2I: continue
            if (c["utt"], round(float(c["start"]), 3), c["sound"]) in appr: continue
            p = f"{WAVS}/{c['cand']}"
            if os.path.exists(p): out.append(dict(path=p, sid=c["sound"], spk=c["speaker"], utt=c["utt"]))
    log("v11 vctk candidates", seen, "machine-passed, not approved, wav present:", len(out)); return out

def child(x, rng):
    f = rng.uniform(1.15, 1.45); q = int(round(f * 100)); g = gcd(100, q)
    return ss.resample_poly(x, 100 // g, q // g).astype(np.float32)   # f x faster: pitch and formants x f

class PL(torch.utils.data.Dataset):
    def __init__(self, items, kind): 
        self.items, self.kind = items, kind
        cnt = {}
        for i in items: cnt[i["sid"]] = cnt.get(i["sid"], 0) + 1
        w = np.array([1.0 / np.sqrt(cnt[i["sid"]]) for i in items]); self.weights = w / w.sum()   # sqrt-balanced over sounds (cons-n would otherwise be 15%)
    def __len__(self): return len(self.items)
    def __getitem__(self, k):
        it = self.items[k]; rng = np.random.default_rng((k * 7919 + int(torch.randint(0, 2**31 - 1, (1,)))) % (2**63)); x = load16(it["path"])
        if self.kind == "child": x = child(x, rng)
        y = 1000 + S2I[it["sid"]]
        x = prep(x) if rng.random() < 0.7 else x / (np.abs(x).max() + 1e-9) * 0.9
        w, lo, hi = finish(x, rng, True, 1.0); return torch.from_numpy(w), lo, hi, y

class Muh(PL):
    def __init__(self, items):
        by = {}
        for i in items:
            if i["sid"] in VOW: by.setdefault(i["spk"], []).append(i)
        cons = [i for i in items if i["sid"] in CONSONANT and i["spk"] in by]; self.by = by; super().__init__(cons, "muh")
    def __getitem__(self, k):
        it = self.items[k]; rng = np.random.default_rng((k * 7919 + int(torch.randint(0, 2**31 - 1, (1,)))) % (2**63)); v = self.by[it["spk"]][int(rng.integers(len(self.by[it["spk"]])))]
        c, w = prep(load16(it["path"])), load16(v["path"]); x = added_vowel(c, w[:int(.4 * SR)], rng); x = x / (np.abs(x).max() + 1e-9) * 0.9
        ww, lo, hi = finish(x, rng, True, 1.0); return torch.from_numpy(ww), lo, hi, 2000 + S2I[it["sid"]]

class AVn(Muh):
    """12-19 cross-voice added vowel ('buh' from two speakers): a consonant cut + a schwa / short-u cut of a RANDOM speaker, asked as the consonant -> wrong (NEG, y = 2000 + consonant). Same label path as Muh in train_tiny11 / train_teacher11."""
    def __init__(self, items):
        PL.__init__(self, [i for i in items if i["sid"] in CONSONANT], "av"); self.vows = [i for i in items if i["sid"] in VOW]
    def __getitem__(self, k):
        it = self.items[k]; rng = np.random.default_rng((k * 7919 + int(torch.randint(0, 2**31 - 1, (1,)))) % (2**63)); v = self.vows[int(rng.integers(len(self.vows)))]
        c, w = prep(load16(it["path"])), load16(v["path"]); x = added_vowel(c, w[:int(.4 * SR)], rng); x = x / (np.abs(x).max() + 1e-9) * 0.9
        ww, lo, hi = finish(x, rng, True, 1.0); return torch.from_numpy(ww), lo, hi, 2000 + S2I[it["sid"]]

class AVc(PL):
    """12-19 ROOT-CAUSE FIX: in-domain added vowel. T2's AV/SCHWA failures are ~all in the chk stratum (real crowd-phone Chaski clips + a clean Hillenbrand 'uh/ah/er/ih/eh' tail; the teacher accepts ~70%),
    while the VCTK splices of Muh/AVn were already rejected 95% by v6 (tf1 hit 100% on them and nothing transferred to chk).
    consonant = a REAL TRAIN clip (registry arm chk weighted x4, plus the other non-hillenbrand train consonant clips), tail = a Hillenbrand TRAIN vowel tail, recipe of build_t2 / build_pairs7 (prep, added_vowel, no extra degrade),
    asked as the consonant -> NEG (y = 2000 + consonant). The same clip is a positive in the base mixture (arm chk), so the net must find the tail, not the clip."""
    def __init__(self, log=print, lst="all"):
        if lst != "all": raise ValueError("ds11.AVc reads Chaski / web / Hillenbrand clips: INTERNAL only. A clean build uses ds_clean.AV(mode='avc').")   # 12-21
        reg = [json.loads(l) for l in open(os.path.join(V6, "registry6.jsonl"))]
        cons = [r for r in reg if r["split"] == "train" and r["src"] != "hillenbrand" and r["arm"] in ("chk", "base", "r2", "r3") and r["sid"] in CONSONANT and r["sid"] in S2I]
        self.tails = [r["path"] for r in reg if r["src"] == "hillenbrand" and r["split"] == "train" and r["id"].endswith(tuple(VOWEL_TAIL_KEYS))]
        items = [dict(path=r["path"], sid=r["sid"], arm=r["arm"]) for r in cons]
        PL.__init__(self, items, "avc"); w = np.array([4.0 if i["arm"] == "chk" else 1.0 for i in items]) * self.weights; self.weights = w / w.sum()
        log("v11 AVc consonant clips", len(items), "(chk", sum(i["arm"] == "chk" for i in items), ") hillenbrand train tails", len(self.tails))
    def __getitem__(self, k):
        it = self.items[k]; rng = np.random.default_rng((k * 7919 + int(torch.randint(0, 2**31 - 1, (1,)))) % (2**63)); c = prep(load16(it["path"])); w = load16(self.tails[int(rng.integers(len(self.tails)))])
        x = added_vowel(c, w, rng); x = x / (np.abs(x).max() + 1e-9) * 0.9; ww, lo, hi = finish(x, rng, True, 1.0); return torch.from_numpy(ww), lo, hi, 2000 + S2I[it["sid"]]

def build(data, mix_s="", log=print, extra_packs=(), lst="all", newmix=0.15):
    if lst == "clean":   # 12-21: clean builds never touch the v11 parts below (AVc = Chaski + Hillenbrand, cuts of all 60 speakers incl. the dev speakers)
        import ds_clean; return ds_clean.build(data, mix_s, log, extra_packs, lst, newmix)
    mx = ds9.build(data, mix_s, log, extra_packs, lst, newmix); it = unused_cuts(log)
    pl, ch, mu = PL(it, "pl"), PL(it, "child"), Muh(it); parts, shares = [pl, ch, mu], [PLMIX, CHILDMIX, MUHMIX]
    if AVMIX > 0: parts.append(AVn(it)); shares.append(AVMIX)
    if AVCMIX > 0: parts.append(AVc(log)); shares.append(AVCMIX)
    log("v11 parts: PL", len(pl), "CHILD", len(ch), "MUH", len(mu), "AV", len(parts[3]) if AVMIX > 0 else 0, "shares PL/CHILD/MUH/AV/AVC", PLMIX, CHILDMIX, MUHMIX, AVMIX, AVCMIX)
    from data import Mixed
    ex = sum(shares); return Mixed(list(mx.parts) + parts, list(mx.mix * (1 - ex)) + shares)

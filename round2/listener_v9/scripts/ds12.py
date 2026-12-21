"""v12 (gauntlet B, 12-20): ds11 + PHONE-CHANNEL POSITIVES (PHP) and phone-ised negatives (PHN), so the channel itself is not evidence of "wrong".
PHP: clean correct TRAIN clips (registry src != chaski, arms base/r2/r3, consonants AND vowels, not hillenbrand-only-vowel-heavy: hillenbrand capped by sqrt weights) + machine-passed VCTK PL cuts,
     put through the SAME chain build_av.phonise uses for the AVc/phone-ised eval rows (300-3400 Hz band-limit, mu-law 8 kHz codec, noise floor, long lead/trail silence, 2 s pad). 30% use the fixed eval-chain (fixed=True, pad 2 s) so the exact chain is seen too.
     label: registry clips y = sound (plain CE), PL cuts y = 1000 + sound (teacher-agree rule as before).
PHN: phone-ised same-voice muh / cross-voice added-vowel NEGATIVES (y = 2000 + consonant), same chain, so channel carries no label.
Shares (env): PHPMIX (default 0), PHNMIX (default 0). Everything else as ds11. No T2 / cal / p7 speakers (registry train split only; VCTK train speakers)."""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds11
from ds11 import *
PHPMIX, PHNMIX = float(os.environ.get("PHPMIX", "0")), float(os.environ.get("PHNMIX", "0")); PHCHILD = float(os.environ.get("PHCHILD", "0"))   # PHCHILD: share of PHP/PHN clips pitch+formant raised (child voice) BEFORE the phone chain
import importlib.util
_s = importlib.util.spec_from_file_location("phonise_mod", os.path.join(os.path.dirname(os.path.abspath(__file__)), "phonise_mod.py")); _m = importlib.util.module_from_spec(_s); _s.loader.exec_module(_m); phonise = _m.phonise

def _ph(x, rng):
    if PHCHILD > 0 and rng.random() < PHCHILD: x = ds11.child(x, rng)
    x = prep(x) if rng.random() < 0.7 else x / (np.abs(x).max() + 1e-9) * 0.9
    if rng.random() < 0.3: x = phonise(x, rng, fixed=True, pad_to=2.0)
    else: x = phonise(x, rng)
    return x
class PHP(PL):
    def __init__(self, cuts, log=print):
        reg = [json.loads(l) for l in open(os.path.join(V6, "registry6.jsonl"))] + [json.loads(l) for l in open(os.path.join(os.path.dirname(V6), "listener_v7", "work", "registry7_extra.jsonl"))]
        fix = json.load(open(os.path.join(V9, "work", "v9_regfix.json"))); rr = []
        for r in reg:
            f = fix.get(r["id"])
            if f is not None:
                if f["action"] == "drop": continue
                r = dict(r); r["path"] = f["path"]
            rr.append(r)
        self.reg = [dict(path=r["path"], sid=r["sid"], plain=True) for r in rr if r["split"] == "train" and r["src"] != "chaski" and r["arm"] in ("base", "r2", "r3", "pcoll") and r["sid"] in S2I and os.path.exists(r["path"])]
        self.pl = [dict(path=i["path"], sid=i["sid"], plain=False) for i in cuts if i["sid"] in S2I]
        items = self.reg + self.pl; PL.__init__(self, items, "php")
        cs = np.array([1.0 if i["sid"] in CONSONANT else 0.5 for i in items]); w = self.weights * cs; isr = np.array([1.0 if i["plain"] else 0.0 for i in items]); w = w / w.sum(); w = 0.5 * isr * w / (isr * w).sum() + 0.5 * (1 - isr) * w / ((1 - isr) * w).sum(); self.weights = w / w.sum()   # half real registry clips, half VCTK cuts   # consonants first: muh / added-vowel is a consonant question
        log("v12 PHP clips: registry", len(self.reg), "PL", len(self.pl))
    def __getitem__(self, k):
        it = self.items[k]; rng = np.random.default_rng((k * 7919 + int(torch.randint(0, 2**31 - 1, (1,)))) % (2**63)); x = _ph(load16(it["path"]), rng)
        y = S2I[it["sid"]] + (0 if it["plain"] else 1000); w, lo, hi = finish(x, rng, True, 1.0); return torch.from_numpy(w), lo, hi, y
class PHN(PL):
    def __init__(self, cuts):
        self.mh, self.av = Muh(cuts), AVn(cuts); items = self.mh.items + self.av.items; PL.__init__(self, items, "phn")
        self.vby = self.mh.by; self.vows = self.av.vows
    def __getitem__(self, k):
        it = self.items[k]; rng = np.random.default_rng((k * 7919 + int(torch.randint(0, 2**31 - 1, (1,)))) % (2**63))
        v = (self.vby[it["spk"]][int(rng.integers(len(self.vby[it["spk"]])))] if (it["spk"] in self.vby and rng.random() < 0.5) else self.vows[int(rng.integers(len(self.vows)))])
        c, w = prep(load16(it["path"])), load16(v["path"]); x = added_vowel(c, w[:int(.4 * SR)], rng); x = x / (np.abs(x).max() + 1e-9) * 0.9
        if PHCHILD > 0 and rng.random() < PHCHILD: x = ds11.child(x, rng)
        x = phonise(x, rng, fixed=True, pad_to=2.0) if rng.random() < 0.3 else phonise(x, rng); ww, lo, hi = finish(x, rng, True, 1.0); return torch.from_numpy(ww), lo, hi, 2000 + S2I[it["sid"]]

def build(data, mix_s="", log=print, extra_packs=(), lst="all", newmix=0.15):
    mx = ds11.build(data, mix_s, log, extra_packs, lst, newmix)
    if lst == "clean" or (PHPMIX <= 0 and PHNMIX <= 0): return mx   # 12-21: clean mixture already has its own phone-channel parts
    cuts = unused_cuts(log); parts, shares = [], []
    if PHPMIX > 0: parts.append(PHP(cuts, log)); shares.append(PHPMIX)
    if PHNMIX > 0: parts.append(PHN(cuts)); shares.append(PHNMIX)
    from data import Mixed
    ex = sum(shares); return Mixed(list(mx.parts) + parts, list(mx.mix * (1 - ex)) + shares)

"""CLEAN training mixture (2026-12-21): only allow-listed sources (round2/clean_allowlist.json, enforced by allowlist.py). No child speech, no ReadingCraft / teacher clips, no unclear-licence audio.
Same label protocol as ds11 (train_teacher11 / train_tiny11 read it unchanged):  y = sound | 47 (not a clean sound) | 1000 + sound (pseudo-label) | 2000 + asked consonant (added vowel / letter name -> wrong).
Parts (share of draws, env CLEANMIX="iso,dyn,rep,pl,pitch,muh,avn,avc,ln,php"):
  ISO   approved VCTK cut-outs of TRAIN speakers (isolated-sound positives)                                   y = sound
  DYN   artefact / added vowel / two sounds made from ISO clips                                                y = 47
  REP   stage-1 replay: Common Phone (adult brackets, no 'teens') + L2-ARCTIC (NC) phone cuts, train split     y = sound
  PL    machine-passed VCTK cuts never approved (train speakers), trusted only when the teacher agrees         y = 1000 + sound
  PITCH the PL cuts with pitch + formants raised by resampling (ADULT speech, resampled: not child recordings) y = 1000 + sound
  MUH   consonant cut + schwa / short-u cut of the SAME speaker, asked as the consonant                        y = 2000 + consonant
  AVN   the same with a vowel of a RANDOM speaker                                                              y = 2000 + consonant
  AVC   clean replacement of ds11.AVc: approved VCTK consonant cut-out + a lengthened VCTK vowel tail (uh/o/er/i/e), half of them through the phone chain   y = 2000 + consonant
  LN    synthetic letter names from VCTK cuts (b = b+ee, f = e+f, k = k+ay ...), asked as the letter's sound   y = 2000 + sound
  PHP   phone-channel POSITIVES (ISO / PL clips through phonise) so the channel is not evidence of 'wrong'     y = sound | 1000 + sound
Dev speakers (allow-list 'dev_speakers', 10 VCTK speakers) are never in any part: they fit the thresholds."""
import os, sys, json, glob, collections, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib6 import *
from data import SegData, finish, collate, Mixed, fit_window
from augment import tempo
import allowlist as AL
import importlib.util
_s = importlib.util.spec_from_file_location("phonise_mod", os.path.join(os.path.dirname(os.path.abspath(__file__)), "phonise_mod.py")); _m = importlib.util.module_from_spec(_s); _s.loader.exec_module(_m); phonise = _m.phonise
from math import gcd
import scipy.signal as ss
V9 = os.path.join(R2, "listener_v9"); CUT3 = os.path.join(R2, "vctk_cuts", "work", "cut3"); WAVS = CUT3 + "/cand_wavs"
VOW = ("schwa", "short-u"); TAILS = ("short-u", "short-o", "r-er", "short-i", "short-e", "schwa")
MIX_DEFAULT = "0.14,0.06,0.22,0.10,0.05,0.09,0.05,0.13,0.05,0.11"; NAMES = ("ISO", "DYN", "REP", "PL", "PITCH", "MUH", "AVN", "AVC", "LN", "PHP")
PACKS = [os.path.join(os.path.dirname(R2), AL.SRC[s]["pack"]) for s in ("common_phone", "l2_arctic")]

def model_gated():
    """file names of approved cut-outs that were kept only because the OLD (dirty) v6 teacher's top-1 agreed with the label (basis v6_top1_agree, 10 hard classes). Critic objection 1 (12-21): a dirty model must not choose clean clips.
    They are NOT used as approved positives; they go back into the pseudo-label pool like every other machine-passed cut (the CLEAN teacher decides)."""
    return {json.loads(l)["file"] for l in open(os.path.join(R2, "vctk_cuts", "manifest_approved.jsonl")) if json.loads(l).get("basis") != "ear_confirmed_class" and json.loads(l).get("basis") != "unmarked_class"}
HUMAN_OK = AL.A.get("human_approved_cutouts", {})   # round 4 (12-22): Kamal approved the 313 as a set by ear -> they are approved positives again, recorded as a BULK human approval
def excluded_cutouts():
    """model-gated cut-outs that may NOT be approved positives: all of them, unless the allow-list records a human approval of exactly that set."""
    g = model_gated()
    if HUMAN_OK.get("approval") and HUMAN_OK.get("count") == len(g) and os.environ.get("CLEAN_DROP_313") != "1": return set()
    return g
def cutouts_313_status(): return HUMAN_OK["approval"] if not excluded_cutouts() and HUMAN_OK.get("approval") else "left out (chosen by the old v6 teacher, no human approval)"
def approved(split, log=print):
    """approved VCTK cut-outs (v9_pos rows with src vctk_cut) of the wanted speaker split, WITHOUT the model-gated ones. Every row is checked against the allow-list."""
    gated = excluded_cutouts() if os.environ.get("CLEAN_KEEP_V6_GATED") != "1" else set()   # CLEAN_KEEP_V6_GATED=1 only reproduces rounds 1-2 (cl1 / cl2); never for a release
    rows = [json.loads(l) for l in open(os.path.join(V9, "work", "v9_pos.jsonl"))]; rows = [r for r in rows if r["src"] == "vctk_cut" and AL.vspk(r["spk"]) not in AL.DENY_SPK and AL.split_of(r["spk"]) == split and r["sid"] in S2I and os.path.basename(r["path"]) not in gated]
    return AL.guard_split(rows, split, "ds_clean.approved")
def cuts(split, log=print):
    """machine-passed VCTK cuts that were never approved (as ds11.unused_cuts), wanted speaker split only."""
    appr = set(); gated = excluded_cutouts() if os.environ.get("CLEAN_KEEP_V6_GATED") != "1" else set()
    for l in open(os.path.join(R2, "vctk_cuts", "manifest_approved.jsonl")):
        m = json.loads(l)
        if m["file"] not in gated: appr.add((m["utterance"].replace(".wav", ""), round(float(m["start"]), 3), m["sound"]))   # a model-gated cut is an ordinary candidate again
    out = []
    for f in sorted(glob.glob(CUT3 + "/cands_*.jsonl")):
        for l in open(f):
            c = json.loads(l)
            if not c["checks"]["pass"] or c["sound"] not in S2I or (c["utt"], round(float(c["start"]), 3), c["sound"]) in appr: continue
            if c["speaker"] in AL.DENY_SPK or AL.split_of(c["speaker"]) != split: continue
            p = f"{WAVS}/{c['cand']}"
            if os.path.exists(p): out.append(dict(path=p, sid=c["sound"], spk=c["speaker"], utt=c["utt"], src="vctk_cut_unapproved", grp="adult", id="cut3/" + c["cand"]))
    return AL.guard_split(out, split, "ds_clean.cuts")
def packs(log=print):
    pk = [AL.clean_pack(p) for p in PACKS]
    for p in pk: AL.assert_pack_clean(p); log("clean pack", p.clean_source, "train rows", sum(r["split"] == "train" for r in p.idx), "excluded by row rule", p.excluded)
    return pk
def pitch_up(x, rng):
    f = rng.uniform(1.15, 1.45); q = int(round(f * 100)); g = gcd(100, q); return ss.resample_poly(x, 100 // g, q // g).astype(np.float32)
HOLD = float(os.environ.get("CLEANHOLD", "0"))   # round 2 (12-21): share of vowel / continuant POSITIVES that are time-stretched 1.3-3x (label unchanged). A phonics sound said alone is HELD; the cut-outs are 0.1-0.2 s and the round-1 teacher called held short vowels 'air' / 'ear' / 'ar'.
from data import CONT
def hold(x, sid, rng):
    if HOLD <= 0 or sid not in CONT or len(x) < 800 or rng.random() >= HOLD: return x
    import librosa
    return librosa.effects.time_stretch(np.asarray(x, np.float32), rate=1.0 / rng.uniform(1.3, 3.0), n_fft=512, hop_length=128).astype(np.float32)[: int(0.9 * SR)]
def _rng(k): return np.random.default_rng((k * 7919 + int(torch.randint(0, 2**31 - 1, (1,)))) % (2**63))
def _norm(x): return x / (np.abs(x).max() + 1e-9) * 0.9
def _out(x, rng, y): w, lo, hi = finish(x, rng, True, 1.0); return torch.from_numpy(w), lo, hi, y
def _pre(x, rng): return prep(x) if rng.random() < 0.7 else _norm(x)
def _sqrtw(items, key):
    c = collections.Counter(i[key] for i in items); w = np.array([1.0 / np.sqrt(c[i[key]]) for i in items]); return w / w.sum()
class Base(torch.utils.data.Dataset):
    def __len__(self): return len(self.items)
class Iso(Base):
    def __init__(self, rows): self.items = rows; self.weights = _sqrtw(rows, "sid")
    def __getitem__(self, k): it = self.items[k]; rng = _rng(k); return _out(_pre(hold(it["wave"], it["sid"], rng), rng), rng, S2I[it["sid"]])
class Dyn(Base):
    def __init__(self, rows, tails, ask=False): self.items = rows; self.tails = tails; self.ask = ask; self.weights = np.full(len(rows), 1.0 / len(rows))   # ask=True (verifier rows): y = 2000 + the clip's own sound instead of 47
    def __getitem__(self, k):
        it = self.items[k]; rng = _rng(k); x = it["wave"]; r = rng.random()
        if r < 0.45 or (it["sid"] not in CONSONANT and r < 0.75): x = artefact(x, list(ARTS)[int(rng.integers(len(ARTS)))], rng)
        elif r < 0.80 and it["sid"] in CONSONANT: x = added_vowel(x, load16(self.tails[int(rng.integers(len(self.tails)))]["path"]), rng)
        else: o = self.items[int(rng.integers(len(self.items)))]; x = two_sounds(prep(x)[:int(.6 * SR)], prep(o["wave"])[:int(.6 * SR)], rng)
        return _out(_pre(x, rng), rng, 2000 + S2I[it["sid"]] if self.ask else NEG)
class PL(Base):
    def __init__(self, items, pitch=False): self.items, self.pitch = items, pitch; self.weights = _sqrtw(items, "sid")
    def __getitem__(self, k):
        it = self.items[k]; rng = _rng(k); x = load16(it["path"])
        if self.pitch: x = pitch_up(x, rng)
        return _out(_pre(hold(x, it["sid"], rng), rng), rng, 1000 + S2I[it["sid"]])
class AV(Base):
    """added vowel from cuts. mode muh = same-speaker schwa/short-u; avn = random-speaker schwa/short-u; avc = approved cut-out consonant + lengthened vowel tail, PHONE_NEG of all through the phone chain."""
    def __init__(self, cons, vows, mode, phone=0.0):
        self.mode, self.phone = mode, phone; self.by = collections.defaultdict(list)
        for v in vows: self.by[AL.vspk(v["spk"])].append(v)
        self.vows = vows; self.items = [c for c in cons if c["sid"] in CONSONANT and (mode != "muh" or AL.vspk(c["spk"]) in self.by)]; self.weights = _sqrtw(self.items, "sid")
    def __getitem__(self, k):
        it = self.items[k]; rng = _rng(k); c = prep(it["wave"] if "wave" in it else load16(it["path"]))
        v = self.by[AL.vspk(it["spk"])] if self.mode == "muh" else self.vows; w = load16(v[int(rng.integers(len(v)))]["path"])
        if self.mode == "avc": w = tempo(w, 1.0 / rng.uniform(1.3, 3.0)) if len(w) >= 2048 else np.tile(w, 2)
        else: w = w[:int(.4 * SR)]
        x = _norm(added_vowel(c, w, rng))
        if rng.random() < self.phone: x = phonise(x, rng, fixed=True, pad_to=2.0) if rng.random() < 0.3 else phonise(x, rng)
        return _out(x, rng, 2000 + S2I[it["sid"]])
# letter name = sounds in order; asked as the letter's phonics sound -> wrong. Single-sound names (a, e, i, o, r) are left out: the clip would be a correct clean sound of another class.
LETTERS = {"stop-b": ["stop-b", "long-e"], "stop-d": ["stop-d", "long-e"], "stop-p": ["stop-p", "long-e"], "stop-t": ["stop-t", "long-e"], "cons-v": ["cons-v", "long-e"], "cons-z": ["cons-z", "long-e"], "stop-g": ["stop-j", "long-e"],
           "stop-ck": ["stop-ck", "long-a"], "stop-j": ["stop-j", "long-a"], "cons-f": ["short-e", "cons-f"], "cons-l": ["short-e", "cons-l"], "cons-m": ["short-e", "cons-m"], "cons-n": ["short-e", "cons-n"], "cons-s": ["short-e", "cons-s"],
           "cons-h": ["long-a", "digraph-ch"], "cons-y": ["cons-w", "long-i"], "extra-x": ["short-e", "stop-ck", "cons-s"], "extra-qu": ["stop-ck", "cons-y", "long-oo"], "short-u": ["cons-y", "long-oo"], "cons-w": ["stop-d", "short-u", "stop-b", "cons-l", "cons-y", "long-oo"]}
class LN(Base):
    def __init__(self, allcuts):
        self.by = collections.defaultdict(list)
        for c in allcuts: self.by[c["sid"]].append(c)
        self.items = [dict(sid=s) for s, seq in LETTERS.items() if s in S2I and all(self.by[q] for q in seq)] * 50; self.weights = np.full(len(self.items), 1.0 / len(self.items))
    def __getitem__(self, k):
        it = self.items[k]; rng = _rng(k); parts = []
        for q in LETTERS[it["sid"]]:
            x = load16(self.by[q][int(rng.integers(len(self.by[q])))]["path"]); x = x / (rms(x) + 1e-9)
            if q not in CONSONANT and len(x) >= 2048: x = tempo(x, 1.0 / rng.uniform(1.2, 2.5))
            parts.append(fade6(x.astype(np.float32), 160))
        out = parts[0]
        for p in parts[1:]:
            xf = min(200, len(out) // 4, len(p) // 4); out = np.concatenate([out[:-xf], out[-xf:] * np.linspace(1, 0, xf) + p[:xf] * np.linspace(0, 1, xf), p[xf:]]) if xf > 8 else np.concatenate([out, p])
        x = _norm(out.astype(np.float32))
        if rng.random() < 0.3: x = phonise(x, rng)
        return _out(x, rng, 2000 + S2I[it["sid"]])
class PHP(Base):
    def __init__(self, iso, pl):
        self.items = [dict(r, plain=True) for r in iso] + [dict(r, plain=False) for r in pl]; w = _sqrtw(self.items, "sid") * np.array([1.0 if i["sid"] in CONSONANT else 0.5 for i in self.items]); isr = np.array([1.0 if i["plain"] else 0.0 for i in self.items])
        if isr.all() or not isr.any(): self.weights = w / w.sum()   # only one kind given (verifier rows: approved cut-outs only)
        else: w = 0.5 * isr * w / (isr * w).sum() + 0.5 * (1 - isr) * w / ((1 - isr) * w).sum(); self.weights = w / w.sum()
    def __getitem__(self, k):
        it = self.items[k]; rng = _rng(k); x = _pre(hold(it["wave"] if "wave" in it else load16(it["path"]), it["sid"], rng), rng); x = phonise(x, rng, fixed=True, pad_to=2.0) if rng.random() < 0.3 else phonise(x, rng)
        return _out(x, rng, S2I[it["sid"]] + (0 if it["plain"] else 1000))
def build(data="", mix_s="", log=print, extra_packs=(), lst="clean", newmix=0.15):
    """signature of ds9.build / ds11.build. data, extra_packs, newmix are IGNORED on purpose: a clean build has one fixed, allow-listed source list (a caller cannot add an arm or a pack)."""
    if lst != "clean": raise AL.CleanViolation("ds_clean.build is only for --list clean")
    iso = approved("train", log); un = cuts("train", log); pk = packs(log)
    for r in iso: r["wave"] = load16(r["path"])
    everything = iso + un; AL.guard_split(everything, "train", "ds_clean.build")
    tails = [c for c in everything if c["sid"] in TAILS]; vows = [c for c in everything if c["sid"] in VOW]
    parts = [Iso(iso), Dyn(iso, tails), SegData(pk, ("train",), True, None, 2, 1.0), PL(un), PL(un, True), AV(un, vows, "muh", 0.4), AV(un, vows, "avn", 0.4), AV(iso, tails, "avc", 0.5), LN(everything), PHP(iso, un)]
    for i in parts[2].items: AL.check(pk[i[0]].idx[i[1]], "ds_clean REP")
    mix = [float(m) for m in (os.environ.get("CLEANMIX") or MIX_DEFAULT).split(",")]; assert len(mix) == len(parts)
    counts = collections.Counter(AL.check(r) for r in everything); counts.update(collections.Counter(pk[i[0]].clean_source for i in parts[2].items))
    spk = {AL.vspk(r["spk"]) for r in everything}; assert not (spk & AL.DEV), "dev speaker in training"
    log("CLEAN mixture", dict(zip(NAMES, mix)), "HOLD", HOLD, "| rows by source", dict(counts), "| VCTK train speakers", len(spk), "| sizes", {n: len(p) for n, p in zip(NAMES, parts)}, "| 313 cut-outs:", cutouts_313_status(), "| allow-list", AL.A["version"], AL.ALLOW_MD5)
    keep = [i for i, m in enumerate(mix) if m > 0]; mx = Mixed([parts[i] for i in keep], [mix[i] for i in keep]); mx.clean_counts = dict(counts); mx.clean_mix = dict(zip(NAMES, mix), HOLD=HOLD, v6_gated_cutouts_used=os.environ.get("CLEAN_KEEP_V6_GATED") == "1", cutouts_313=cutouts_313_status()); mx.clean_speakers = len(spk); return mx

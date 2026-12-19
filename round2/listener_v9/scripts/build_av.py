"""Added-vowel (AV) detector data.   (2026-12-19)  Run ON SPARK:  nice -n 10 ~/kamal/sound-garden-listen/venv/bin/python -I build_av.py [N_TRAIN] [N_VAL]
One question: "is there a vowel / schwa after the target consonant?"  y=1: a clean isolated consonant clip + a vowel tail appended (30-200 ms, level 0.4-1.3 x clip RMS,
0-30 ms crossfade, 0-20 ms gap; 50% same-voice vowel when the speaker has one, else a random TRAIN speaker's vowel; 35% built with lib6.added_vowel = the T2 constructor).
y=0: the clean consonant clip itself (30% extended by looping its last 80 ms so clip length is not a cue). Vowel-target clips are 'n/a' (the rule skips the detector for vowel asks): not trained on.
Train-split speakers only. Internal validation = 10% of speakers held out by hash (still train-split). NEVER T2 / CAL / p7 speakers (asserted). 'piper' (TTS voice also in T2/p7 rows) excluded.
Features exactly as the listener: trim/window/logmel of listener_v4_features (the augmented window w from data.finish -> logmel(w)).  Writes listener_v9/av/av_{train,val}.npz (env AVDIR overrides the folder; v2 = child-group clips removed, Chaski clips drawn 3x)"""
import os, sys, json, pickle, hashlib, collections, numpy as np, torch
R = os.path.expanduser("~/kamal/phonics-model/round2"); V9 = R + "/listener_v9"; OUT = V9 + "/" + os.environ.get("AVDIR", "av"); os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, R + "/listener_v7/scripts"); sys.path.insert(0, R + "/listener_v4/scripts"); sys.path.insert(0, R + "/listener_v7/export")
from lib6 import *
from data import finish
import phonechain
from listener_v4_features import logmel
torch.set_num_threads(1)
CHKW = float(os.environ.get("CHKW", "3"))   # v2: real crowd-phone clips (Chaski train speakers, 2+ s, noisy) drawn 3x more often: v1 flagged 90% of them as vowel
VOWELS = {s for s in SIDS if s not in CONSONANT}
def jl(p): return [json.loads(l) for l in open(p)]
def build_pools():
    reg = jl(R + "/listener_v6/registry6.jsonl") + jl(R + "/listener_v7/work/registry7_extra.jsonl"); fix = json.load(open(V9 + "/work/v9_regfix.json")); new = jl(V9 + "/work/v9_pos.jsonl")
    cons, vow = [], []
    for r in reg:
        if r["split"] != "train" or r["arm"] not in ("base", "chk", "pcoll") or r["spk"] == "piper" or r.get("grp") == "child": continue   # no child recordings (Hillenbrand child speakers)
        f = fix.get(r["id"])
        if f and f["action"] == "drop": continue
        p = f["path"] if f else r["path"]
        if r["sid"] in CONSONANT and r["src"] != "hillenbrand": cons.append(dict(path=p, sid=r["sid"], spk=r["spk"], src="reg:" + r["arm"]))
        elif r["src"] == "hillenbrand" and r["id"].endswith(tuple(VOWEL_TAIL_KEYS)): vow.append(dict(path=p, spk=r["spk"], src="hil"))
        elif r["sid"] in VOWELS and len(r.get("dur", 1)) if False else r["sid"] in VOWELS: vow.append(dict(path=p, spk=r["spk"], src="reg"))
    for r in new:
        if r["split"] != "train" or r["spk"] == "piper" or r.get("grp") == "child": continue
        if r["sid"] in CONSONANT:
            if r.get("vowel_fix") in (None, "untouched", "keep", "cut", "keep_via_source"): cons.append(dict(path=r["path"], sid=r["sid"], spk=r["spk"], src="v9:" + r["src"].split(":")[0]))
        elif r["sid"] in VOWELS: vow.append(dict(path=r["path"], spk=r["spk"], src="v9v"))
    return cons, vow
def is_val(spk): return int(hashlib.md5(spk.encode()).hexdigest(), 16) % 10 == 0
WC = {}
def wv(p):
    if p not in WC: WC[p] = load16(p)
    return WC[p]
def degr(x, G):
    t = torch.from_numpy(np.asarray(x, np.float32))[None]; return phonechain.degrade(t, torch.zeros(1, dtype=torch.long), torch.full((1,), len(x)), G)[0].numpy().astype(np.float32)
def tail_av(c, v, rng):
    c = np.asarray(c, np.float32); c = c / (np.abs(c).max() + 1e-9); v = prep(v); L = int(rng.uniform(.03, .2) * SR); s = int(rng.uniform(0, max(1, min(len(v) - L, .1 * SR)))); v = v[s:s + L]
    v = fade6(v / rms(v) * rms(c) * rng.uniform(.4, 1.3), max(2, min(len(v) // 2, int(rng.uniform(.005, .03) * SR))))
    gap = np.zeros(int(rng.uniform(0, .02) * SR), np.float32); xf = int(rng.uniform(0, .03) * SR); xf = min(xf, len(c) // 4, len(v) // 2)
    if len(gap) == 0 and xf > 8: return np.concatenate([c[:-xf], c[-xf:] * np.linspace(1, 0, xf) + v[:xf] * np.linspace(0, 1, xf), v[xf:]]).astype(np.float32)
    return np.concatenate([c, gap, v]).astype(np.float32)
def extend(c, rng):   # loop the last 80 ms 1-3 times (continuants stay continuants) so that negatives are not systematically shorter than positives
    c = np.asarray(c, np.float32); L = int(.08 * SR)
    if len(c) < 2 * L: return c
    seg = c[-L:] * np.hanning(L).astype(np.float32); out = c
    for _ in range(int(rng.integers(1, 4))):
        h = L // 2; out = np.concatenate([out[:-h], out[-h:] + seg[:h], seg[h:]]) if len(out) > h else out
    return out.astype(np.float32)

PHONE = float(os.environ.get("PHONE", "0")); MULTI = float(os.environ.get("MULTI", "0"))   # v3: PHONE = prob. of the phone-channel chain on a sample, MULTI = prob. of a longer multi-phone base clip
import scipy.signal as _ss
def phonise(x, rng, fixed=False, pad_to=None):
    """phone channel: level, 300-3400 Hz band-limit, optional room reverb, codec (8 kHz mu-law), long leading/trailing silence (total <= ~2.5 s so prepare()'s 2 s cut keeps the sound), noise floor that also fills the silence.
    fixed=True = the deterministic evaluation chain (300-3400, mu-law, white noise 15 dB SNR, level 0.5, padded to pad_to s with a random lead); eval clips are NEVER training clips."""
    x = np.asarray(x, np.float32); x = x / (np.abs(x).max() + 1e-9)
    lo, hi = (300., 3400.) if fixed else (rng.uniform(250, 400), rng.uniform(3000, 3800)); sos = _ss.butter(4, [lo, hi], "bandpass", fs=SR, output="sos"); x = _ss.sosfilt(sos, x).astype(np.float32)
    if not fixed and rng.random() < 0.35:
        L = int(rng.uniform(.1, .5) * SR); ir = rng.standard_normal(L) * np.exp(-np.arange(L) / SR * 6.9 / rng.uniform(.1, .5)); ir[0] = 1; w = rng.uniform(.2, .6)
        x = (x * (1 - w) + _ss.fftconvolve(x, ir * 0.4)[:len(x)] * w).astype(np.float32)
    if fixed or rng.random() < 0.6:   # codec: 8 kHz resample + mu-law 8 bit
        y = _ss.resample_poly(x, 1, 2); y = y / (np.abs(y).max() + 1e-9); mu = 255.; q = np.round(np.sign(y) * np.log1p(mu * np.abs(y)) / np.log1p(mu) * 127) / 127; y = np.sign(q) * ((1 + mu) ** np.abs(q) - 1) / mu
        x = _ss.resample_poly(y, 2, 1).astype(np.float32)[:len(x)] if len(x) >= 2 else x
    x = x / (np.abs(x).max() + 1e-9) * (0.5 if fixed else rng.uniform(.08, .9))
    if pad_to is not None: tot = int(pad_to * SR); lead = int(rng.uniform(0, max(1, tot - len(x)))) if tot > len(x) else 0; trail = max(0, tot - len(x) - lead)
    else: lead = int(rng.uniform(0, 1.0) * SR); trail = int(rng.uniform(0, max(0.01, min(1.5, 2.5 - lead / SR - len(x) / SR))) * SR)
    n = lead + len(x) + trail; act = rms(x); snr = 15.0 if fixed else rng.uniform(5, 32)
    nz = (rng.standard_normal(n).astype(np.float32) if (fixed or rng.random() < 0.5) else pink(n, rng)) * act * 10 ** (-snr / 20) / 1.0
    out = nz.copy(); out[lead:lead + len(x)] += x; return out.astype(np.float32)
def multi_base(c, g, rng):
    """longer multi-phone base with a clean (vowel-free) ending: the same consonant clip repeated 2-3 times with gaps, or two different consonant clips. returns (wave, sid-of-last-sound)"""
    a = prep(c)[:int(.7 * SR)]
    if rng.random() < 0.7:
        out = a
        for _ in range(int(rng.integers(1, 3))): out = np.concatenate([out, np.zeros(int(rng.uniform(.05, .3) * SR), np.float32), a * rng.uniform(.7, 1.1)])
        return out.astype(np.float32), None
    o = g.cons[int(rng.choice(len(g.cons), p=g.w))]; b = prep(wv(o["path"]))[:int(.7 * SR)]; return two_sounds(a, b, rng).astype(np.float32), S2I[o["sid"]]
class Gen:
    def __init__(s, cons, vow, split):
        keep = (lambda sp: is_val(sp)) if split == "val" else (lambda sp: not is_val(sp))
        s.cons = [c for c in cons if keep(c["spk"])]; s.vow = [v for v in vow if keep(v["spk"])]; s.vby = collections.defaultdict(list)
        for v in s.vow: s.vby[v["spk"]].append(v)
        cnt = collections.Counter(c["sid"] for c in s.cons); w = np.array([(CHKW if c["src"] == "reg:chk" else 1.0) / np.sqrt(cnt[c["sid"]]) for c in s.cons]); s.w = w / w.sum()
        tw = np.array([3.0 if v["src"] == "hil" else 1.0 for v in s.vow]); s.tw = tw / tw.sum()
        s.G = torch.Generator(); s.G.manual_seed(7)
    def sample(s, k, seed):
        rng = np.random.default_rng(seed * 1000003 + k); s.G.manual_seed(int(seed * 1000003 + k) % (2**62))
        c = s.cons[int(rng.choice(len(s.cons), p=s.w))]; x = np.asarray(wv(c["path"]), np.float32); y = int(rng.random() < 0.5); sid = S2I[c["sid"]]
        if MULTI > 0 and rng.random() < MULTI: x, last = multi_base(x, s, rng); sid = sid if last is None else last
        if y == 1:
            vs = s.vby.get(c["spk"]);
            v = vs[int(rng.integers(len(vs)))] if (vs and rng.random() < 0.5) else s.vow[int(rng.choice(len(s.vow), p=s.tw))]
            vw = wv(v["path"])
            if rng.random() < 0.35: x = added_vowel(x, vw, rng)
            else: x = tail_av(x, vw, rng)
        elif rng.random() < 0.3 and c["src"] != "reg:chk": x = extend(x, rng)
        if rng.random() < (0.5 if c["src"] == "reg:chk" else 0.35): x = degr(x, s.G)
        if PHONE > 0 and rng.random() < PHONE: x = phonise(x, rng)
        x = prep(x) if rng.random() < 0.7 else x / (np.abs(x).max() + 1e-9) * 0.9
        w, lo, hi = finish(x, rng, True, 1.0); return logmel(np.asarray(w, np.float32)).astype(np.float16), y, sid, c["src"]
_G = None
def work(a):
    global _G
    k0, k1, split, seed = a; out = [_G.sample(k, seed) for k in range(k0, k1)]
    return out
def init(cons, vow, split):
    global _G; _G = Gen(cons, vow, split)
if __name__ == "__main__":
    NT = int(sys.argv[1]) if len(sys.argv) > 1 else 160000; NV = int(sys.argv[2]) if len(sys.argv) > 2 else 12000
    cons, vow = build_pools(); print("pools: consonant clips", len(cons), collections.Counter(c["src"] for c in cons).most_common(), "vowel tails", len(vow), flush=True)
    # speaker-disjointness: no T2 / cal / p7 speaker (also without a vc_ prefix) among training speakers
    M = pickle.load(open(V9 + "/t2/meta_cache.pkl", "rb")); bad = {str(s).replace("vc_", "") for k in ("t2", "cal", "p7") for s in M[k]["spk"]} - {"piper"}
    tr_spk = {c["spk"] for c in cons} | {v["spk"] for v in vow}; hit = [s for s in tr_spk if any(b and b in s for b in bad)]; print("training speakers", len(tr_spk), "overlap with T2/cal/p7:", hit[:10]); assert not hit
    import multiprocessing as mp
    for split, n, seed in (("val", NV, 11), ("train", NT, 5)):
        g = Gen(cons, vow, split); print(split, "consonant clips", len(g.cons), "vowel clips", len(g.vow), "speakers", len({c['spk'] for c in g.cons}), flush=True)
        ch = [(i, min(i + 500, n), split, seed) for i in range(0, n, 500)]
        with mp.get_context("fork").Pool(6, initializer=init, initargs=(cons, vow, split)) as P: res = [r for part in P.imap(work, ch) for r in part]
        X = np.stack([r[0] for r in res]); y = np.array([r[1] for r in res], np.int8); sid = np.array([r[2] for r in res], np.int16); src = np.array([r[3] for r in res])
        np.savez(f"{OUT}/av_{split}.npz", X=X, y=y, sid=sid, src=src); print("saved", split, X.shape, "pos frac", y.mean(), flush=True)

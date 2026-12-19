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
        c = s.cons[int(rng.choice(len(s.cons), p=s.w))]; x = np.asarray(wv(c["path"]), np.float32); y = int(rng.random() < 0.5)
        if y == 1:
            vs = s.vby.get(c["spk"]);
            v = vs[int(rng.integers(len(vs)))] if (vs and rng.random() < 0.5) else s.vow[int(rng.choice(len(s.vow), p=s.tw))]
            vw = wv(v["path"])
            if rng.random() < 0.35: x = added_vowel(x, vw, rng)
            else: x = tail_av(x, vw, rng)
        elif rng.random() < 0.3 and c["src"] != "reg:chk": x = extend(x, rng)
        if rng.random() < (0.5 if c["src"] == "reg:chk" else 0.35): x = degr(x, s.G)
        x = prep(x) if rng.random() < 0.7 else x / (np.abs(x).max() + 1e-9) * 0.9
        w, lo, hi = finish(x, rng, True, 1.0); return logmel(np.asarray(w, np.float32)).astype(np.float16), y, S2I[c["sid"]], c["src"]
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

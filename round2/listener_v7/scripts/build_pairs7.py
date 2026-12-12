"""Calibration / evaluation pairs for v7 (model independent). Every row = (wave, asked sound, is_correct) with its source set, condition and speaker. Written once to work/pairs7.pkl, scored by score_pairs7.py.
 sets:  val   = validation speakers (web small voices + Hillenbrand val), clean copy AND phone-degraded copy (cond = clean | phone)
        chk   = Chaski held-out crowd-phone speakers (11), real phone audio (never in any training; also used leave-one-speaker-out for thresholds)
        T1c   = cleaned test (2 speakers) clean AND phone-degraded copy
        ear   = the owner's 188 ear-labelled speaker clips (asked as intended sound)
        nn    = NNCES children, held-out child speakers (phone cuts) [if the pack exists]; nnval = NNCES val children
 negative types: NEAR (neighbour sound), RAND (random other sound), AV (consonant + vowel tail, asked as the consonant), ART (clip/hum/noise/buzz/... artefact, asked as intended sound), LN (letter name, asked as the letter's sound)
 python -I build_pairs7.py"""
import os, sys, json, pickle, collections, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib6 import *
import evalsets, phonechain
from evalsets import NEAR_KEYS
rng = np.random.default_rng(707); G = torch.Generator(); G.manual_seed(707)
reg = [json.loads(l) for l in open(os.path.join(V6, "registry6.jsonl"))]; neg = [json.loads(l) for l in open(os.path.join(V6, "neg6.jsonl"))]
rows = []; WC = {}
def wv(path):
    if path not in WC: WC[path] = load16(path)
    return WC[path]
def degr(x):
    x = np.asarray(x, np.float32); t = torch.from_numpy(x)[None]; y = phonechain.degrade(t, torch.zeros(1, dtype=torch.long), torch.full((1,), len(x)), G)[0].numpy(); return y.astype(np.float32)
def feat(x):   # condition features of a raw clip: noise floor (10th pct frame energy re loudest, dB) and 95% spectral rolloff (Hz)
    x = np.asarray(x, np.float32); x = x / (np.abs(x).max() + 1e-9); n = len(x) // 400
    if n < 3: return 0.0, 4000.0
    e = 10 * np.log10((x[:n * 400].reshape(n, 400) ** 2).mean(1) + 1e-12); nf = float(np.percentile(e, 10) - e.max())
    S = np.abs(np.fft.rfft(x)) ** 2; c = np.cumsum(S) / (S.sum() + 1e-12); ro = float(np.searchsorted(c, 0.95) * 16000 / 2 / len(c)); return nf, ro
def add(set_, cond, typ, wave, ask, correct, spk, src, accept=None, tag="", verdict=""):
    nf, ro = feat(wave); rows.append(dict(set=set_, cond=cond, type=typ, wave=np.asarray(wave, np.float32), ask=int(ask), correct=bool(correct), spk=spk, src=src, accept=list(accept if accept is not None else [ask]), nf=nf, ro=ro, tag=tag, verdict=verdict))
vow_pool = {s: [r for r in reg if r["src"] == "hillenbrand" and r["split"] == s and r["id"].endswith(tuple(VOWEL_TAIL_KEYS))] for s in ("val", "test")}
def partner(acc):
    sid = SIDS[acc[0]]
    while True:
        p = S2I[NEAR_KEYS[sid][int(rng.integers(len(NEAR_KEYS[sid])))]] if rng.random() < 0.85 else int(rng.integers(47))
        if p not in acc: return p
def rand_other(acc):
    while True:
        p = int(rng.integers(47))
        if p not in acc: return p
def family(set_, cond, x, acc, spk, src, split, tag, consonant, n_near=3, n_rand=2, degrade=False):
    """one positive + its negatives. x = prepped raw clip."""
    f = degr if degrade else (lambda z: z)
    add(set_, cond, "pos", f(x), acc[0], True, spk, src, acc, tag)
    for _ in range(n_near): add(set_, cond, "NEAR", f(x), partner(acc), False, spk, src, acc, tag)
    for _ in range(n_rand): add(set_, cond, "RAND", f(x), rand_other(acc), False, spk, src, acc, tag)
    k = list(ARTS)[int(rng.integers(len(ARTS)))]; add(set_, cond, "ART", f(artefact(x, k, rng)), acc[0], False, spk, src, acc, tag + ":" + k)
    if consonant and vow_pool[split if split in vow_pool else "val"]:
        vp = vow_pool[split if split in vow_pool else "val"]; add(set_, cond, "AV", f(added_vowel(x, wv(vp[int(rng.integers(len(vp)))]["path"]), rng)), acc[0], False, spk, src, acc, tag)
for split, setname in (("val", "val"), ("test", "T1c")):
    pos = [r for r in reg if r["split"] == split and r["arm"] == "base" and (setname == "val" or r["src"] in ("web_readnaturally", "web_jbdowse"))]
    for r in pos:
        x = prep(wv(r["path"])); acc = [S2I[a] for a in r["accept"]]; cons = r["sid"] in CONSONANT and r["src"] != "hillenbrand"
        for cond, dg in (("clean", False), ("phone", True)): family(setname, cond, x, acc, r["spk"], r["src"], split, r["id"], cons, degrade=dg)
    for r in neg:   # letter names + added-vowel TTS clips
        if r["split"] != split or r["kind"] == "jugnu_known_wrong": continue
        x = prep(wv(r["path"])); a = S2I[r["intended"]]; typ = "LN" if r["kind"].startswith("letter_name") else "AV"
        for cond, dg in (("clean", False), ("phone", True)): add(setname, cond, typ, degr(x) if dg else x, a, False, r["spk"], r["kind"], [a], r["id"])
for r in reg:
    if r["arm"] == "chk" and r["split"] == "test":
        x = prep(wv(r["path"])); acc = [S2I[a] for a in r["accept"]]; family("chk", "phone", x, acc, r["spk"], "chaski", "test", r["id"], True)
# ear review (round 4 speaker output; never trained on)
rev = json.load(open(os.path.join(V6, "ear_review.json")))["rows"]; RAW = os.path.join(R2, "speaker_r4", "listen_raw")
for r in rev:
    x = prep(load16(os.path.join(RAW, r["model"], r["sid"] + ".wav"))); add("ear", "clean", "pos" if r["verdict"] == "correct" else ("close" if r["verdict"] == "close" else "wrong"), x, S2I[r["sid"]], r["verdict"] == "correct", r["model"], "ear", tag=r["model"] + "/" + r["sid"], verdict=r["verdict"])
# NNCES children (phone cuts), if the pack exists
NN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "work", "nnces")
if os.path.exists(NN + ".npy"):
    from data import Pack, make_segment
    pk = Pack(NN); cnt = collections.Counter()
    for i, m in enumerate(pk.idx):
        if m["split"] not in ("test", "val"): continue
        sid = m["sid"]; k = (m["spk"], sid)
        if cnt[k] >= 3: continue
        cnt[k] += 1; r_ = np.random.default_rng(i); seg = pk.get(i); x = prep(make_segment(seg, m["core_off"], m["core_len"], sid, r_, "iso")); acc = [S2I[sid]]
        family("nn" if m["split"] == "test" else "nnval", "phone", x, acc, m["spk"], "nnces", m["split"], f"nn{i}", sid in CONSONANT, n_near=2, n_rand=1)
pickle.dump(rows, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "work", "pairs7.pkl"), "wb"))
print(len(rows), collections.Counter((r["set"], r["cond"], r["type"]) for r in rows))

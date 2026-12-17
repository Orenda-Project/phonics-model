"""v9 step 1: content match of every isolated SOURCE clip (speaker-model 'iso_*' set, parent of aug_safe) against the listener registry (all splits) and the eval packs (pairs7: val, T1c, chk, ear).
Purpose: (a) leak check: a source that matches a val/test/ear clip must NOT be a training positive; (b) find which registry training clips are the iso clips that map.tsv judges (vowel-carrying m/n/sh/l/y).
usage: python -I match9.py OUT.json   (CPU, run with nice 10)"""
import os, sys, json, pickle, numpy as np, scipy.signal as ss
sys.path.insert(0, os.path.expanduser("~/kamal/phonics-model/round2/listener_v4/scripts")); from data import load16
R = os.path.expanduser("~/kamal/phonics-model/round2"); MIX = R + "/speaker_r10/data/mix"
reg = [json.loads(l) for l in open(R + "/listener_v6/registry6.jsonl")] + [json.loads(l) for l in open(R + "/listener_v7/work/registry7_extra.jsonl")]
cand = []   # (kind, id, sid, wave, split)
for r in reg:
    if r["src"] == "hillenbrand": continue
    cand.append(("reg", r["id"], r["sid"], load16(r["path"]), r["split"]))
pk = pickle.load(open(R + "/listener_v7/work/pairs7.pkl", "rb")); seen = set()
SIDS = json.load(open(R + "/listener_v7/export/sids.json")) if os.path.exists(R + "/listener_v7/export/sids.json") else None
sys.path.insert(0, R + "/listener_v4/scripts"); from v4lib import SIDS as S47
for p in pk:
    if p["type"] != "pos" or p["set"] not in ("val", "T1c", "chk", "ear"): continue
    key = (p["set"], p["tag"])
    if key in seen: continue
    seen.add(key); cand.append(("pack_" + p["set"], p["tag"], S47[p["accept"][0]], p["wave"], p["set"]))
print("candidates", len(cand), flush=True)
def norm(x): x = x - x.mean(); return x / (np.linalg.norm(x) + 1e-9)
cw = [(c, norm(np.asarray(c[3], np.float32))) for c in cand]
def best(a, sid):
    a = norm(a); out = []
    for c, b in cw:
        if c[2] != sid: continue
        if not (0.5 < len(a) / max(1, len(b)) < 2.0): continue
        v = ss.fftconvolve(a, b[::-1], mode="full").max(); out.append((float(v), c[0], c[1], c[4]))
    out.sort(reverse=True); return out[:3]
# unique iso sources: from aug_safe manifest (source -> sound) + vc_aug sources are sound_out clips (not in mix)
M = [json.loads(l) for l in open(R + "/aug_safe/manifest.jsonl")]; src = {}
for m in M: src[m["source"]] = m["sound"]
res = {}
for k, (f, sid) in enumerate(sorted(src.items())):
    y = load16(MIX + "/wavs/" + f); res[f] = dict(sid=sid, best=best(y, sid), dur=len(y) / 16000)
    if k % 100 == 0: print(k, len(src), flush=True)
json.dump(res, open(sys.argv[1], "w"))

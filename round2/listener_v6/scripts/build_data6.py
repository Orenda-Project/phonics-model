"""build the v6 registry: all real isolated clips (merged duplicates -> accept sets), speaker-disjoint split, Hillenbrand vowels cut from hVd words, letter-name sets, eval pack."""
import os, sys, json, glob, hashlib, pickle, collections, numpy as np, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib6 import *
import scipy.signal as ss
from math import gcd
OUT = V6; os.makedirs(os.path.join(OUT, "clips6", "hillen"), exist_ok=True)
def md5(p): return hashlib.md5(open(p, "rb").read()).hexdigest()
rows = []   # positives
# ---- 1. Hillenbrand 1995 hVd words: cut the vowel nucleus (Start..End) -> isolated vowel
H = os.path.join(OUT, "raw", "hillen"); tim = {}
for l in open(os.path.join(H, "timedata.dat")):
    p = l.split()
    if len(p) == 5 and p[0][:1] in "mwbg" and p[0][1:3].isdigit(): tim[p[0]] = (float(p[1]), float(p[2]))
by = collections.defaultdict(list)
for k in tim: by[k[0]].append(k[:3])
spk_order = {g: sorted(set(v)) for g, v in by.items()}
for k, (a, b) in sorted(tim.items()):
    g, spk, v = k[0], k[:3], k[3:]
    if v not in HIL: continue
    f = [p for p in (os.path.join(H, d, k + ".wav") for d in ("men", "women", "kids")) if os.path.exists(p)]
    if not f: continue
    y, sr = sf.read(f[0], dtype="float32"); y = y if y.ndim == 1 else y.mean(1)
    if sr != SR: y = ss.resample_poly(y, SR // gcd(SR, sr), sr // gcd(SR, sr)).astype(np.float32)
    seg = fade6(y[int(a / 1000 * SR):int(b / 1000 * SR)], 160)
    if len(seg) < 1600: continue
    p = os.path.join(OUT, "clips6", "hillen", k + ".wav"); sf.write(p, seg, SR)
    sp = hil_split(spk, spk_order[g].index(spk)); grp = "child" if g in "bg" else "adult"
    rows.append(dict(id="hil/" + k, path=p, sid=HIL[v], accept=[HIL[v]], spk="hil_" + spk, src="hillenbrand", grp=grp, accent="US", split=sp, arm="base", dur=len(seg) / SR))
print("hillenbrand clips", sum(r["src"] == "hillenbrand" for r in rows))
# ---- 2. website + teacher real clips (round2/data manifest + webharvest round 2), duplicates of one audio file merged into accept sets
raw = []
for l in open(os.path.join(R2, "data", "manifest.jsonl")):
    r = json.loads(l)
    if r["kind"] != "real": continue
    raw.append(dict(id=r["id"], path=os.path.join(R2, "data", r["path"]), sid=r["sid"], spk=r["voice"], accent=r.get("accent", "unknown"), src=r.get("source_collection", "")))
for l in open(os.path.join(KM, "webharvest", "manifest.jsonl")):
    r = json.loads(l)
    if r.get("round") != 2: continue
    raw.append(dict(id="wh2/" + r["path"], path=os.path.join(KM, "webharvest", r["path"]), sid=r["sid"], spk="wh_" + r["spk"][4:], accent=r.get("accent", "unknown"), src=r["source"]))
grp = collections.OrderedDict()
for r in raw: grp.setdefault((r["spk"], md5(r["path"])), []).append(r)
for (spk, h), rs in grp.items():
    r = rs[0]; acc = sorted({x["sid"] for x in rs}, key=SIDS.index)
    split = "test" if spk in TEST_WEB else ("val" if spk in VAL_WEB else ("negonly" if spk in NEG_ONLY else "train"))
    arm = "r2" if spk in R2ARM else "base"
    rows.append(dict(id=r["id"], path=r["path"], sid=acc[0], accept=acc, spk=spk, src=r["src"], grp="adult", accent=r["accent"], split=split, arm=arm, dur=None))
# round 3 harvest (GitHub phonics repos, filename-mapped, NOT ear-checked): separate arm r3
m3 = os.path.join(OUT, "raw", "h3", "manifest3.json")
if os.path.exists(m3):
    for r in json.load(open(m3))["pos"]:
        rows.append(dict(id="h3/" + os.path.basename(r["path"]), path=r["path"], sid=r["sid"], accept=[r["sid"]], spk=r["spk"], src="gh:" + r["repo"], grp="adult", accent="unknown", split="train", arm="r3", dur=None))
with open(os.path.join(OUT, "registry6.jsonl"), "w") as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + "\n")
c = collections.Counter((r["split"], r["arm"], r["src"] if r["src"] == "hillenbrand" else "web", r["grp"]) for r in rows)
for k, v in sorted(c.items()): print(k, v)
print("speakers per split", {s: len({r["spk"] for r in rows if r["split"] == s}) for s in ("train", "val", "test", "negonly")})
# leak check: no speaker in more than one split
sp2 = collections.defaultdict(set)
for r in rows: sp2[r["spk"]].add(r["split"])
assert all(len(v) == 1 for v in sp2.values()), [k for k, v in sp2.items() if len(v) > 1]
# ---- 3. letter-name clips (real voices) -> wav 16k
ln = []
d = os.path.join(KM, "webharvest", "raw2", "od")
for f in sorted(glob.glob(d + "/?-name.mp3")):
    L = os.path.basename(f)[0]; y = load16(f); p = os.path.join(OUT, "clips6", "ln_od_%s.wav" % L); sf.write(p, y, SR)
    if L in LETTER2SID: ln.append(dict(id="ln_od_" + L, path=p, intended=LETTER2SID[L], spk="wh_w104", kind="letter_name_real", split="train"))
import pyarrow.parquet as pq
t = pq.read_table(os.path.join(OUT, "raw", "alpha", "a.parquet")).to_pydict(); seen = set()
for i, L in enumerate(t["text"]):
    if not L.isupper() or L.lower() not in LETTER2SID: continue
    p = os.path.join(OUT, "clips6", "ln_alpha_%s.wav" % L); open(p + ".tmp", "wb").write(t["audio"][i]["bytes"]); y = load16(p + ".tmp"); os.remove(p + ".tmp"); sf.write(p, y, SR)
    ln.append(dict(id="ln_alpha_" + L, path=p, intended=LETTER2SID[L.lower()], spk="alpha_nl_f", kind="letter_name_real", split="val"))
# old negatives (TTS letter names, added vowel, jugnu) keep the v3 roles train / val / T3
for l in open(os.path.join(R2, "data", "negatives.jsonl")):
    r = json.loads(l)
    if r["neg_type"] == "near_miss": continue
    ln.append(dict(id=r["id"], path=os.path.join(R2, "data", r["path"]), intended=r["intended_sid"], spk=r.get("lineage", ""), kind=r["neg_type"], split={"T3": "test"}.get(r["role"] if "role" in r else "", None)))
sp = json.load(open(os.path.join(R2, "listener", "splits.json")))["items"]
for r in ln:
    if r["split"] is None: r["split"] = {"T3": "test", "train": "train", "val": "val"}[sp[r["id"]]["role"]]
with open(os.path.join(OUT, "neg6.jsonl"), "w") as f:
    for r in ln: f.write(json.dumps(r) + "\n")
print("static negatives", collections.Counter((r["kind"], r["split"]) for r in ln))

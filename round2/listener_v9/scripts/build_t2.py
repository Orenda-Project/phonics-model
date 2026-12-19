"""T2: a bigger FROZEN held-out test set for the on-device listener, plus a calibration extension (cal) for per-sound thresholds.   (2026-12-19)
Run ON SPARK: nice -n 10 ~/kamal/sound-garden-listen/venv/bin/python -I build_t2.py    (writes listener_v9/t2/)

T2 (never in any training list; speakers disjoint from train; checked against v9_pos / registry train rows by speaker and path):
  hil_test   adult+child Hillenbrand TEST speakers (29), 12 vowels, clean and phone-degraded copy      [registry split=test, not in pairs7 before]
  t1c        T1c clean + phone rows copied from pairs7 (2 web test speakers: consonants + vowels, letter names, added-vowel)
  chk        Chaski test speakers (11), real crowd-phone clips, copied from pairs7
  chk_vc     voice-converted / pitch-tempo variants (owner ear-approved aug_safe 'kept') of Chaski TEST speakers' clips  [excluded from every training list]
  ln_hi      26 real Hindi-speaker letter names of the TEST speakers (neg7_extra split=test; never used in pairs7)
  extra negatives: SCHWA = consonant clip + 'uh' tail ('muh', the commonest child error) from test-speaker vowels; asked as the consonant.
CAL (calibration extension, NOT part of T2): the same kind of rows built from aug_safe variants of VAL speakers (not in training, not in T2), clean + phone copy.
Row fields as pairs7 (set, cond, type, wave, ask, correct, spk, src, accept, nf, ro, tag) + id, stratum, md5.
Writes t2/t2_rows.pkl, t2/cal_rows.pkl, t2/T2_MANIFEST.tsv (one line per row with md5 of the float32 wave), t2/T2_SUMMARY.json."""
import os, sys, json, pickle, hashlib, collections, numpy as np, torch
R = os.path.expanduser("~/kamal/phonics-model/round2"); V7S = R + "/listener_v7/scripts"; OUT = R + "/listener_v9/t2"; os.makedirs(OUT, exist_ok=True)
sys.path.insert(0, V7S); sys.path.insert(0, R + "/listener_v4/scripts")
from lib6 import *
import evalsets, phonechain
from evalsets import NEAR_KEYS
rng = np.random.default_rng(1219); G = torch.Generator(); G.manual_seed(1219)
reg = [json.loads(l) for l in open(R + "/listener_v6/registry6.jsonl")]; regx = [json.loads(l) for l in open(R + "/listener_v7/work/registry7_extra.jsonl")]; neg = [json.loads(l) for l in open(R + "/listener_v6/neg6.jsonl")]
negx = [json.loads(l) for l in open(R + "/listener_v7/work/neg7_extra.jsonl")]
spl = collections.defaultdict(set)
for r in reg + regx: spl[r["spk"]].add(r["split"])
rows = []; cal = []; WC = {}
def wv(p):
    if p not in WC: WC[p] = load16(p)
    return WC[p]
def degr(x):
    x = np.asarray(x, np.float32); t = torch.from_numpy(x)[None]; return phonechain.degrade(t, torch.zeros(1, dtype=torch.long), torch.full((1,), len(x)), G)[0].numpy().astype(np.float32)
def feat(x):
    x = np.asarray(x, np.float32); x = x / (np.abs(x).max() + 1e-9); n = len(x) // 400
    if n < 3: return 0.0, 4000.0
    e = 10 * np.log10((x[:n * 400].reshape(n, 400) ** 2).mean(1) + 1e-12); nf = float(np.percentile(e, 10) - e.max())
    S = np.abs(np.fft.rfft(x)) ** 2; c = np.cumsum(S) / (S.sum() + 1e-12); ro = float(np.searchsorted(c, 0.95) * 16000 / 2 / len(c)); return nf, ro
def add(dst, stratum, set_, cond, typ, wave, ask, correct, spk, src, accept, tag=""):
    nf, ro = feat(wave); dst.append(dict(stratum=stratum, set=set_, cond=cond, type=typ, wave=np.asarray(wave, np.float32), ask=int(ask), correct=bool(correct), spk=spk, src=src, accept=list(accept), nf=nf, ro=ro, tag=tag))
vowtail = {s: [r for r in reg if r["src"] == "hillenbrand" and r["split"] == s and r["id"].endswith(tuple(VOWEL_TAIL_KEYS))] for s in ("val", "test")}
uhtail = {s: [r for r in vowtail[s] if r["id"].endswith("uh")] for s in ("val", "test")}
def partner(acc):
    sid = SIDS[acc[0]]
    while True:
        p = S2I[NEAR_KEYS[sid][int(rng.integers(len(NEAR_KEYS[sid])))]] if rng.random() < 0.85 else int(rng.integers(47))
        if p not in acc: return p
def rand_other(acc):
    while True:
        p = int(rng.integers(47))
        if p not in acc: return p
def family(dst, stratum, set_, cond, x, acc, spk, src, split, tag, consonant, n_near=2, n_rand=1, degrade=False):
    f = degr if degrade else (lambda z: z)
    add(dst, stratum, set_, cond, "pos", f(x), acc[0], True, spk, src, acc, tag)
    for _ in range(n_near): add(dst, stratum, set_, cond, "NEAR", f(x), partner(acc), False, spk, src, acc, tag)
    for _ in range(n_rand): add(dst, stratum, set_, cond, "RAND", f(x), rand_other(acc), False, spk, src, acc, tag)
    k = list(ARTS)[int(rng.integers(len(ARTS)))]; add(dst, stratum, set_, cond, "ART", f(artefact(x, k, rng)), acc[0], False, spk, src, acc, tag + ":" + k)
    if consonant:
        vp = vowtail[split if split in vowtail else "val"]; add(dst, stratum, set_, cond, "AV", f(added_vowel(x, wv(vp[int(rng.integers(len(vp)))]["path"]), rng)), acc[0], False, spk, src, acc, tag)
        up = uhtail[split if split in uhtail else "val"]; add(dst, stratum, set_, cond, "SCHWA", f(added_vowel(x, wv(up[int(rng.integers(len(up)))]["path"]), rng)), acc[0], False, spk, src, acc, tag + ":schwa")
# ---- 1. hillenbrand test speakers (vowels), clean + phone copy
for r in reg:
    if r["split"] == "test" and r["arm"] == "base" and r["src"] == "hillenbrand":
        x = prep(wv(r["path"])); acc = [S2I[a] for a in r["accept"]]
        for cond, dg in (("clean", False), ("phone", True)): family(rows, "hil_test", "T2", cond, x, acc, r["spk"], "hillenbrand", "test", r["id"], False, degrade=dg)
# ---- 2/3. T1c (clean+phone) and chk rows copied from pairs7 (already built there, frozen again here with md5); SCHWA negatives added for their consonant positives
pk = pickle.load(open(R + "/listener_v7/work/pairs7.pkl", "rb"))
for p in pk:
    if p["set"] in ("T1c", "chk"):
        d = dict(p); d["stratum"] = "t1c" if p["set"] == "T1c" else "chk"; d["set"] = "T2"; d["wave"] = np.asarray(p["wave"], np.float32); d["tag"] = p["tag"]; rows.append(d)
for p in pk:
    if p["set"] in ("T1c", "chk") and p["type"] == "pos" and SIDS[p["ask"]] in CONSONANT and p["src"] != "hillenbrand":
        up = uhtail["test"]; x = np.asarray(p["wave"], np.float32)   # already degraded for phone rows; the tail is added on top of the same clip
        add(rows, "t1c" if p["set"] == "T1c" else "chk", "T2", p["cond"], "SCHWA", added_vowel(x, wv(up[int(rng.integers(len(up)))]["path"]), rng), p["ask"], False, p["spk"], p["src"], p["accept"], p["tag"] + ":schwa")
# ---- 4. aug_safe variants: Chaski TEST speakers -> T2 (chk_vc); VAL speakers -> calibration extension
d = pickle.load(open(R + "/speaker_tiny/data/items8.pkl", "rb")); BAD = {"readingcraft", "human_teacher"}
tr = [i for i in d["items"] if i["split"] == "train" and i["coll"] not in BAD]
def item_spk(i): return "chk_" + i["id"].split("_")[1] if i["coll"] == "chaski" else i["srcspk"]
iso = {f"iso_{k:05d}.wav": i for k, i in enumerate(tr)}
FIVE = {"cons-m", "cons-n", "digraph-sh", "cons-l", "cons-y"}; cmap = {}
for l in open(R + "/speaker_r10/data/mix/cleanvow/map.tsv"):
    f, sid, act = l.rstrip("\n").split("\t")[:3]; cmap[f] = (sid, act)
CV = R + "/speaker_r10/data/mix/cleanvow/wavs"
def fate(fname, sid, src_file):
    if sid not in FIVE: return "orig"
    if fname in cmap:
        a = cmap[fname][1]
        if a == "keep": return "orig"
        if a == "cut" and os.path.exists(f"{CV}/cv_{fname}"): return f"{CV}/cv_{fname}"
        return None
    if src_file in cmap and cmap[src_file][1] == "keep": return "orig"
    return None
M = [json.loads(l) for l in open(R + "/aug_safe/manifest.jsonl")]; M = [m for m in M if m["status"] == "kept"]
cnt = collections.Counter(); per_clip = collections.Counter()
for m in M:
    i = iso[m["source"]]; sp = item_spk(i); sp_split = spl.get(sp)
    if not sp_split or len(sp_split) != 1: continue
    sp_split = next(iter(sp_split))
    if sp_split == "test" and i["coll"] != "chaski": continue
    if sp_split not in ("test", "val"): continue
    p = fate(m["file"], m["sound"], m["source"])
    if p is None: cnt["dropped_vowel_rule"] += 1; continue
    p = f"{R}/aug_safe/wavs/{m['file']}" if p == "orig" else p
    if per_clip[m["source"]] >= (3 if sp_split == "test" else 2): continue   # a few variants per source clip: the set is not dominated by one clip
    per_clip[m["source"]] += 1
    x = prep(wv(p)); a = S2I[m["sound"]]; cons = m["sound"] in CONSONANT
    if sp_split == "test":
        family(rows, "chk_vc", "T2", "clean", x, [a], "vc_" + sp, "aug_chaski", "test", "aug/" + m["file"], cons)
        cnt["chk_vc_pos"] += 1
    else:
        for cond, dg in (("clean", False), ("phone", True)): family(cal, "cal_vc", "CAL", cond, x, [a], "vc_" + sp, "aug_" + i["coll"], "val", "aug/" + m["file"], cons, n_near=3, n_rand=2, degrade=dg)
        cnt["cal_vc_pos"] += 1
# ---- 5. real letter names of TEST speakers (Hindi speakers, never in pairs7)
for r in negx:
    if r["split"] == "test":
        x = prep(wv(r["path"])); a = S2I[r["intended"]]
        for cond, dg in (("clean", False), ("phone", True)): add(rows, "ln_hi", "T2", cond, "LN", degr(x) if dg else x, a, False, r["spk"], r["kind"], [a], r["id"])
# ---- freeze: ids, md5, manifest
def freeze(lst, pre):
    for k, r in enumerate(lst):
        r["id"] = f"{pre}{k:05d}"; r["md5"] = hashlib.md5(np.asarray(r["wave"], np.float32).tobytes() + str(r["ask"]).encode()).hexdigest()
freeze(rows, "t2_"); freeze(cal, "cal_")
pickle.dump(rows, open(OUT + "/t2_rows.pkl", "wb")); pickle.dump(cal, open(OUT + "/cal_rows.pkl", "wb"))
with open(OUT + "/T2_MANIFEST.tsv", "w") as f:
    f.write("id\tstratum\tcond\ttype\task\tcorrect\tspk\tsrc\ttag\tdur_s\tmd5\n")
    for r in rows: f.write("\t".join(map(str, [r["id"], r["stratum"], r["cond"], r["type"], SIDS[r["ask"]], int(r["correct"]), r["spk"], r["src"], r["tag"], round(len(r["wave"]) / 16000, 3), r["md5"]])) + "\n")
S = dict(t2_rows=len(rows), t2_pos=sum(r["type"] == "pos" for r in rows), t2_wrong=sum(r["type"] != "pos" for r in rows), by_stratum_type={f"{a}|{b}": v for (a, b), v in sorted(collections.Counter((r["stratum"], r["type"]) for r in rows).items())},
         by_cond_pos=dict(collections.Counter(r["cond"] for r in rows if r["type"] == "pos")), speakers=len({r["spk"] for r in rows}), sounds_pos=len({r["ask"] for r in rows if r["type"] == "pos"}), cal_rows=len(cal), cal_pos=sum(r["type"] == "pos" for r in cal), build=dict(cnt),
         t2_md5=hashlib.md5(open(OUT + "/T2_MANIFEST.tsv", "rb").read()).hexdigest())
json.dump(S, open(OUT + "/T2_SUMMARY.json", "w"), indent=1); print(json.dumps(S, indent=1))

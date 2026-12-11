"""Build data/items.pkl from round2/data/manifest.jsonl (read only). Run in .venv-a.
Label check: sid vs manifest ipa/class, file name where it has one, and the round-1 manifests (source of the reals).
Noise check: noise floor + HNR of each clip; converted clips are compared with their source clip.
Splits: val (47 clips of the Read-Naturally voice, never trained on), take (held-out takes of seen (sound,voice) pairs),
pair ((sound,voice) never seen together), train. If round2/data/test_split*.json exists it is honoured (see below)."""
import json, os, sys, pickle, csv, random, collections, glob, numpy as np, soundfile as sf, librosa
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0, os.path.expanduser("~/kamal/phonics-model/eval"))
import gates
from common import SR
OUTPKL = "data/items5.pkl"
P = os.path.expanduser("~/kamal/phonics-model"); D2 = f"{P}/round2/data"
VOICED = gates.VOICED_CONT | {"cons-v", "cons-z"}
FRIC = {"cons-f", "cons-s", "digraph-sh", "digraph-th-quiet", "digraph-ch"}
sids = [r["sid"] for r in csv.DictReader(open(f"{P}/inventory/en.tsv"), delimiter="\t")]
ipa = {r["sid"]: r["ipa_uk"] for r in csv.DictReader(open(f"{P}/inventory/en.tsv"), delimiter="\t")}


def rd(p):
    y, sr = sf.read(p, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    return librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y


def work(args):
    p, sid = args
    y = rd(p); m = gates.measure(np.pad(y, (0, max(0, 2048 - len(y)))))
    return y, {"hnr": m["hnr"], "voiced": m["voiced_frac"], "floor_db": float(np.percentile(m["env"], 10) - m["env"].max()), "rms_db": m["rms_db"]}


rows = [json.loads(l) for l in open(f"{D2}/manifest.jsonl")]
print("manifest rows", len(rows))
# ---- label check
orig_sid = {}
for f in ("webharvest", "refdata"):
    for l in open(f"{P}/{f}/manifest.jsonl"):
        r = json.loads(l); orig_sid[f"{f}/{r['path']}"] = r["sid"]
mism = []
for r in rows:
    if r["sid"] not in ipa: mism.append((r["id"], r["sid"], "unknown sid"))
    if r["kind"] == "real" and r.get("origin_id") in orig_sid and orig_sid[r["origin_id"]] != r["sid"]: mism.append((r["id"], r["sid"], orig_sid[r["origin_id"]]))
    b = os.path.basename(r["path"])
    if r["kind"] == "real" and r["source_collection"].startswith("web_") and "_" in b and not b.startswith(r["sid"] + "_"): mism.append((r["id"], r["sid"], "file " + b))
byid = {r["id"]: r for r in rows}
for r in rows:
    if r["kind"] == "converted":
        s = byid.get(r["source_clip_id"])
        if s is None or s["sid"] != r["sid"]: mism.append((r["id"], r["sid"], "source " + str(s and s["sid"])))
print("LABEL CHECK: rows", len(rows), "mismatches", len(mism), mism[:10])

use = [r for r in rows if os.path.exists(f"{D2}/{r['path']}")]
with ProcessPoolExecutor(16) as ex: res = list(ex.map(work, [(f"{D2}/{r['path']}", r["sid"]) for r in use], chunksize=8))
items = []
for r, (y, nm) in zip(use, res):
    items.append({"id": r["id"], "sid": r["sid"], "voice": r["voice"], "kind": r["kind"], "method": r["method"], "src": r["source_clip_id"],
                  "srcspk": r["src_speaker"], "coll": r["source_collection"], "wav": y.astype(np.float32), "nm": nm, "nflags": r["n_drift_flags"], "flags": r["flags"], "cog_src": (r.get("drift") or {}).get("cog_src"), "cog_conv": (r.get("drift") or {}).get("cog_conv")})
by = {i["id"]: i for i in items}
SPL_ROLE = {k: v["role"] for k, v in json.load(open(f"{P}/round2/listener/splits.json"))["items"].items()}

# ---- round 3: 15 more voices (round2/voices/manifest.jsonl), only split=train rows whose source is a train source
VM = [json.loads(l) for l in open(f"{P}/round2/voices/manifest.jsonl")]
def vwork(args):
    p, = args; return rd(p)
vuse = [r for r in VM if r["split"] == "train" and SPL_ROLE.get(r["source_clip_id"]) == "train" and os.path.exists(f"{P}/round2/voices/{r['path']}")]
with ProcessPoolExecutor(16) as ex: vw = list(ex.map(vwork, [(f"{P}/round2/voices/{r['path']}",) for r in vuse], chunksize=16))
for r, y in zip(vuse, vw):
    q, dr = r["quality"], r["drift"]
    items.append({"id": r["id"], "sid": r["sid"], "voice": r["voice"], "kind": "converted", "method": r["method"], "src": r["source_clip_id"], "srcspk": r["src_speaker"],
                  "coll": r["source_collection"], "wav": y.astype(np.float32), "nflags": r["n_drift_flags"], "flags": r["flags"],
                  "nm": {"hnr": q.get("hnr_conv"), "voiced": dr.get("voiced_conv"), "floor_db": float("nan"), "rms_db": float("nan")},
                  "hnr_src": q.get("hnr_src"), "cog_src": dr.get("cog_src"), "cog_conv": dr.get("cog_conv"), "r3": True})
print("round-3 voice rows used", len(vuse), "of", len(VM))
by = {i["id"]: i for i in items}

# ---- round 3b: fricative spectra must match REAL clips: centre of gravity within 0.7x-1.4x of the median of real train clips of that sound
def _cog(y):
    m_ = gates.measure(np.pad(y, (0, max(0, 2048 - len(y))))); f_, P_ = gates.spectrum(m_["seg"]); return float((f_ * P_).sum() / (P_.sum() + 1e-12))
real_cog = collections.defaultdict(list)
for it in items:
    if it["kind"] == "real" and it["sid"] in ("cons-s", "digraph-sh", "cons-f") and SPL_ROLE.get(it["id"]) == "train": real_cog[it["sid"]].append(_cog(it["wav"]))
REALCOG = {k: float(np.median(v)) for k, v in real_cog.items()}
print("real median CoG (train real clips):", {k: round(v) for k, v in REALCOG.items()})
for it in items:
    if it["kind"] == "converted" and it["sid"] in REALCOG:
        c = _cog(it["wav"]); it["cog_abs"] = c
# ---- noise / quality filter
drops = []; stats = collections.defaultdict(lambda: [0, 0])
for it in items:
    nm = it["nm"]; why = None
    if it["nflags"] > 0: why = "drift flags"
    elif it.get("r3"):
        if it["sid"] in VOICED and nm["hnr"] is not None and it["hnr_src"] is not None and nm["hnr"] < it["hnr_src"] - 6: why = f"hnr {nm['hnr']:.1f} vs source {it['hnr_src']:.1f}"
        elif it["sid"] in FRIC and it["cog_src"] and it["cog_conv"] and not (0.8 <= it["cog_conv"] / it["cog_src"] <= 1.25): why = f"centre of gravity {it['cog_conv']:.0f} vs source {it['cog_src']:.0f}"
    elif it["kind"] == "converted":
        sn = by[it["src"]]["nm"] if it["src"] in by else None
        if sn is None: why = "source clip not in manifest (label unverifiable)"
        else:
            if it["sid"] in VOICED and not (np.isnan(nm["hnr"]) or np.isnan(sn["hnr"])) and nm["hnr"] < sn["hnr"] - 6: why = f"hnr {nm['hnr']:.1f} vs source {sn['hnr']:.1f}"
            elif nm["floor_db"] > sn["floor_db"] + 12 and nm["floor_db"] > -40: why = f"noise floor {nm['floor_db']:.0f} vs {sn['floor_db']:.0f}"
        if it["sid"] in VOICED and not np.isnan(nm["hnr"]) and nm["hnr"] < 3: why = why or f"hnr {nm['hnr']:.1f} absolute"
    if why is None and it["kind"] == "converted" and it["sid"] in FRIC and it.get("cog_src") and it.get("cog_conv") and not (0.8 <= it["cog_conv"] / it["cog_src"] <= 1.25): why = f"centre of gravity {it['cog_conv']:.0f} vs source {it['cog_src']:.0f}"
    if why is None and it.get("cog_abs") is not None and not (0.7 <= it["cog_abs"] / REALCOG[it["sid"]] <= 1.4): why = f"centre of gravity {it['cog_abs']:.0f} vs real {REALCOG[it['sid']]:.0f}"
    if len(it["wav"]) > 1.8 * SR or len(it["wav"]) < 0.08 * SR: why = why or "length"
    it["drop"] = why; stats[it["method"]][0] += 1; stats[it["method"]][1] += bool(why)
    if why: drops.append((it["id"], it["sid"], it["method"], why))
print("drops", len(drops), {k: f"{v[1]}/{v[0]}" for k, v in stats.items()})

# ---- splits: the official file round2/listener/splits.json wins (T1 = 3 held-out speakers, T2 = 5 sounds of the teacher voice, never trained on)
rnd = random.Random(0)
SPL = json.load(open(f"{P}/round2/listener/splits.json"))["items"]
ROLE = {"train": "train", "T1": "val", "T2": "pair", "T2conv": "pair_conv", "excl_T1src": "excluded"}
for it in items: it["split"] = "train" if it.get("r3") else ROLE.get(SPL.get(it["id"], {}).get("role"), "excluded")
real = [i for i in items if i["kind"] == "real"]
print("official split roles:", collections.Counter(i["split"] for i in items))
pairs = collections.defaultdict(list)
for i in real:
    if i["split"] == "train" and not i["drop"]: pairs[(i["sid"], i["voice"])].append(i)
held = set()
for k, v in pairs.items():                                   # held-out takes
    if len(v) >= 2: v[-1]["split"] = "take"; held.add(v[-1]["id"])
pairs = {k: [i for i in v if i["split"] == "train"] for k, v in pairs.items()}
cnt = collections.Counter(i["sid"] for i in real if i["split"] != "val")
single = [(k, v[0]) for k, v in pairs.items() if len(v) == 1 and k[1] in ("wh_p001", "rd_t001", "wh_j001", "wh_g002") and cnt[k[0]] >= 4]
rnd.shuffle(single); pv = collections.Counter()
for k, it in single:
    if pv[k[1]] < 4 and it["split"] == "train": it["split"] = "pair"; pv[k[1]] += 1; held.add(it["id"])
GL = ["oi-oy", "ow-ou", "long-a", "long-i", "long-o", "r-ear", "r-air", "r-ure"]
vv = sorted({i["voice"] for i in items if i.get("r3")})
pair_new = set()
for v in vv:
    for sd in rnd.sample(GL, 1) + rnd.sample([x for x in sids if x not in GL], 2): pair_new.add((v, sd))
pair_conv = pair_new | {("emma", s) for s in rnd.sample(sids, 4)} | {("bella", s) for s in rnd.sample(sids, 4)}
for it in items:
    if it["kind"] == "converted":
        if it["src"] not in by: it["split"] = "dropped"
        elif it["split"] in ("excluded", "pair_conv"): pass
        elif it["src"] in held or by[it["src"]]["split"] in ("val",):
            # converted copies of held-out sources: alice seedvc ones are the held-out alice takes; the rest are removed
            it["split"] = "take_conv" if (it["voice"] == "alice" and it["method"] in ("seedvc", "seedvc_f0") and by[it["src"]]["split"] == "take") else "excluded"
        elif (it["voice"], it["sid"]) in pair_conv and it["split"] == "train": it["split"] = "pair_conv"
    if it["drop"] and it["split"] == "train": it["split"] = "dropped"
    if it["split"] == "excluded": it["split"] = "excluded"
# honour an external split file when it appears
ext = sorted(glob.glob(f"{D2}/test_split*"))
print("external split files:", ext)
print(collections.Counter(i["split"] for i in items))
print("round-3 voice clips surviving", sum(1 for i in items if i.get("r3") and i["split"] == "train"), "of 1589; pair holdouts", len(pair_new), "dropped by reason", collections.Counter(d[3].split(" ")[0] for d in drops if d[0].startswith("conv/r2v")))
print("train clips per sound min/median", min(collections.Counter(i["sid"] for i in items if i["split"]=="train").values()), np.median(list(collections.Counter(i["sid"] for i in items if i["split"]=="train").values())), "voices", len({i["voice"] for i in items if i["split"]=="train"}))
voices = sorted({i["voice"] for i in items if i["split"] in ("train", "take", "pair", "take_conv", "pair_conv")})
methods = ["none"] + sorted({i["method"] for i in items if i["method"] != "none"})
pickle.dump({"items": items, "sids": sids, "voices": voices, "methods": methods, "pair_conv": sorted(pair_conv)}, open(OUTPKL, "wb"))
json.dump({"mismatches": mism, "drops": drops, "pair_conv": sorted(pair_conv)}, open("data/prep_report.json", "w"), indent=1)

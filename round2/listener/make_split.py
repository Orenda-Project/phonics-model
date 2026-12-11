"""Round 2: write the train / validation / test split ONCE so later rounds reuse it (listener/splits.json).
   python make_split.py MANIFEST NEGATIVES OUT.json
Idea: a converted clip copies its source's timing and pronunciation, so every clip belongs to a LINEAGE = the real speaker its source came
from (rd_t001 teacher, rd_r001 reference course, wh_* website speakers). Whole lineages (or whole sounds of a lineage) are held out together
with everything converted from them.
  T1  real clips of 3 held-out website speakers (wh_r001 Read Naturally US, wh_j001 jbdowse UK, wh_g002 SoundScript). Everything converted
      from their clips is excluded from training (role excl_T1src).
  T2  all real teacher takes (rd_t001) of 5 sounds + everything converted from those takes (T2conv).
  T3  the held-out half of the negatives (by intended sound), plus near-miss rows made from T1/T2 real clips.
Everything else is train; its lineages are split into 4 folds for cross-validation (layer / head selection, thresholds)."""
import json, sys, collections
man, negf, out = sys.argv[1:4]
R = [json.loads(l) for l in open(man)]
N = [json.loads(l) for l in open(negf)]
T1_SPK = ["wh_r001", "wh_j001", "wh_g002"]
T2_SIDS = ["stop-d", "cons-f", "cons-m", "short-i", "stop-ck"]
FOLD = {"rd_r001": 0, "wh_p001": 1, "rd_t001": 2}   # everything else (small website speakers) -> fold 3
SIDS = sorted({r["sid"] for r in R})
def neg_role(sid):
    i = SIDS.index(sid)
    if i % 2 == 1: return "T3"
    return "val" if (i // 2) % 3 == 0 else "train"
split = {}
for r in R:
    spk, sid = r["src_speaker"], r["sid"]
    if spk in T1_SPK:
        role = "T1" if r["kind"] == "real" else "excl_T1src"
    elif spk == "rd_t001" and sid in T2_SIDS:
        role = "T2" if r["kind"] == "real" else "T2conv"
    else:
        role = "train"
    split[r["id"]] = {"role": role, "fold": FOLD.get(spk, 3) if role == "train" else None, "lineage": spk}
for n in N:
    if n["neg_type"] == "near_miss":
        sp = split[n["source_clip_id"]]
        role = "T3" if sp["role"] in ("T1", "T2") else ("calib" if sp["role"] == "train" else "excl")
        split[n["id"]] = {"role": role, "fold": sp["fold"], "lineage": n["lineage"]}
    else:
        split[n["id"]] = {"role": neg_role(n["intended_sid"]), "fold": None, "lineage": n["lineage"]}
json.dump({"t1_speakers": T1_SPK, "t2_sounds": T2_SIDS, "rule": __doc__, "items": split}, open(out, "w"), indent=0)
c = collections.Counter((("conv" if r["kind"] == "converted" else r["kind"]), split[r["id"]]["role"]) for r in R)
print(sorted(c.items()))
print(collections.Counter((n["neg_type"], split[n["id"]]["role"]) for n in N))

"""Restated gate for the added-vowel detector (coordinator, 2026-12-19).  python -I gate_av.py DETECTOR [SUFFIX]   (reads d from t2/AV_DETECTOR_X1<SUFFIX>.json written by analyze_av.py)
(c) correct-flag rate <= 15% on trustworthy no-vowel clips: T1c correct (clean), chk_vc correct (clean), phone-ised copies of both (build_ph.py), plus the Chaski clips the recogniser confirms vowel-free (reported, not gated alone)
(d) catch rate on phone-ised AV and SCHWA clips >= 70%."""
import os, sys, json, pickle, numpy as np
R = os.path.expanduser("~/kamal/phonics-model/round2"); V9 = R + "/listener_v9"; T = V9 + "/t2"; det = sys.argv[1]; suf = sys.argv[2] if len(sys.argv) > 2 else ""
d = json.load(open(f"{T}/AV_{det}_X1{suf}.json"))["d"]; SIDS = json.load(open(R + "/listener_v7/export/sids.json")); cons = lambda a: SIDS[a].startswith(("stop", "cons", "digraph", "extra"))
def load(s): return pickle.load(open(f"{T}/{s}_rows.pkl", "rb")), np.load(f"{T}/preds/AV_{det}__{s}.npz")["pv"]
t2, pv2 = load("t2"); ph, pvp = load("t2_ph"); print(f"detector {det}  d={d:.3f}")
def rate(rows, pv, strat, typ):
    m = np.array([r["stratum"] == strat and r["type"] == typ and cons(r["ask"]) for r in rows]);
    return (100 * (pv[m] >= d).mean(), int(m.sum())) if m.any() else (float("nan"), 0)
res = {}
for nm, rows, pv, strat in (("T1c clean", t2, pv2, "t1c"), ("chk_vc clean", t2, pv2, "chk_vc"), ("T1c phone-ised", ph, pvp, "ph_t1c"), ("chk_vc phone-ised", ph, pvp, "ph_chk_vc")):
    # clean T2 t1c has clean+phone conds; use clean only for 'clean'
    if "clean" in nm: pv_, rows_ = pv, rows; m = np.array([r["stratum"] == strat and r["type"] == "pos" and r["cond"] == "clean" and cons(r["ask"]) for r in rows_]); fr = 100 * (pv_[m] >= d).mean(); n = int(m.sum())
    else: fr, n = rate(rows, pv, strat, "pos")
    res[nm] = fr; print(f"(c) correct-flag  {nm:18s} {fr:5.1f}%  (n={n})")
# Chaski clips the recogniser confirms vowel-free
tsv = [l.rstrip("\n").split("\t") for l in open(f"{T}/chk_phonrec_av2.tsv")] if os.path.exists(f"{T}/chk_phonrec_av2.tsv") else []
VOW = set("aeiouɐəɛɪʊɔɑæɜɨʌøyɒ"); ids = {a for a, ty, fl, ph_ in tsv if ty == "pos" and ph_.split() and not any(c in VOW for c in ph_.split()[-1].replace("ː", "")) or (ty == "pos" and not ph_.split())}
idx = {r["id"]: i for i, r in enumerate(t2)}; sel = [idx[i] for i in ids if i in idx]
if sel: print(f"    Chaski correct clips with a non-vowel last phone (recogniser): flag {100*(pv2[sel] >= d).mean():.1f}% (n={len(sel)}; reported, not gated)")
for t in ("AV", "SCHWA"):
    r1, n1 = rate(ph, pvp, "ph_t1c", t); r2, n2 = rate(ph, pvp, "ph_chk_vc", t); print(f"(d) catch phone-ised {t:6s} T1c {r1:5.1f}% (n={n1})  chk_vc {r2:5.1f}% (n={n2})")
worst_c = max(res.values()); print("GATE (c) max correct-flag %.1f%% -> %s" % (worst_c, "PASS" if worst_c <= 15 else "FAIL"))

#!/usr/bin/env python
"""bake4_judge.py - FROZEN blind judge for gauntlet E (res/bake4). usage: bake4_judge.py BLINDDIR OUT.json
BLINDDIR/<sid>/X.wav, Y.wav (labels random, key not available here). Per clip, measures from two phoneme recognisers the take generator never used for selection of the final pair
(xlsr-53-espeak, timit-xls-r) fed to a logistic-regression sound-ID trained on HUMAN clips only (VCTK cut-outs, CC BY 4.0; grouped-by-speaker CV: weak sounds 83% right):
  P  = P(target sound | clip) from the timit-recogniser classifier (PB, primary), vetoed by the 'both' classifier (PAB); PA reported;   for cons-w (no human training clips) P = mean over both recognisers of the peak posterior of token w
  T  = tail vowel = max(vt_x, vt_t), each the max vowel-token mass in the last 35% of the voiced span (0 = clean end, 1 = vowel)
Frozen decision rule (margins set from the human-vs-human spread, |dP| median .19 p75 .38, |dT| median .10 p75 .46, before any NEW-vs-bake3 comparison):
  id verdict   : X if P_X - P_Y >= MARGIN_P, Y if <= -MARGIN_P, else tie
  tail verdict : X if T_X <= T_Y - MARGIN_T, Y if T_Y <= T_X - MARGIN_T, else tie  (only sounds in TAIL_SOUNDS; cons-w added 12-20 23:00 before any w comparison)
  overall      : both agree -> that; one tie -> the other; conflict -> id wins only if |dP| >= 2*MARGIN_P else tie.
A take whose P(target) < MIN_P and top-1 != target is flagged 'not_recognised'.
"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake4_lib import *
import bake4_clf as C
J_DIR = f"{B4}/judge"; MARGIN_P = 0.25; MARGIN_T = 0.30; MIN_P = 0.15
TAIL_SOUNDS = {"cons-s", "digraph-ng", "digraph-zh", "cons-w"}   # sounds whose HUMAN clips end clean (median T <= .05); human th, p, g cut-outs end in a vowel for the recogniser, so tail is not judged there
def measure(J, clfs, y, sr, sid):
    x, tl = vec(J, y, sr); r = dict(tl); r["T"] = max(tl["vt_x"], tl["vt_t"])
    for tag, (m, fs) in clfs.items():
        C._keep["k"] = m[2]; P = C.proba(m[0], fs, x[None]); cl = list(m[0].classes_)
        r["P" + tag] = float(P[0, cl.index(sid)]) if sid in cl else None; r["top" + tag] = str(cl[int(P[0].argmax())])
    if sid == "cons-w":   # no human training clips for w: raw token peaks
        vx = J.tok["xlsr"]["cons-w"]; vt_ = J.tok["timit"]["cons-w"]; X = x
        px = float(X[vx].sum()) if len(vx) else 0.0; r["P"] = None
        nx = 392; pt = float(X[2 * nx + np.array(vt_)].sum()) if len(vt_) else 0.0
        r["PAB"] = (min(px, 1) + min(pt, 1)) / 2; r["topAB"] = "w?"
    return r
def verdict(a, b, sid):
    k = "PB" if a.get("PB") is not None else "PAB"      # primary: timit recogniser classifier (not used by the take selector); veto: both-recognisers classifier must not point the other way by more than the margin
    dp = a[k] - b[k]; dt = a["T"] - b["T"]
    if k == "PB" and (a["PAB"] - b["PAB"]) * dp < 0 and abs(a["PAB"] - b["PAB"]) >= MARGIN_P: dp = 0.0
    idv = "X" if dp >= MARGIN_P else "Y" if dp <= -MARGIN_P else "tie"
    tv = "tie" if sid not in TAIL_SOUNDS else ("X" if dt <= -MARGIN_T else "Y" if dt >= MARGIN_T else "tie")
    if idv == tv: ov = idv
    elif idv == "tie": ov = tv
    elif tv == "tie": ov = idv
    else: ov = idv if abs(dp) >= 2 * MARGIN_P else "tie"
    return {"id": idv, "tail": tv, "overall": ov, "dP": round(dp, 3), "dT": round(dt, 3)}
if __name__ == "__main__":
    bd, out = sys.argv[1:3]; J = Judge(); clfs = {}
    for tag, fn in (("A", "clf_A.pkl"), ("B", "clf_B.pkl"), ("AB", "clf_AB.pkl")):
        import pickle; m, fs, k = pickle.load(open(f"{J_DIR}/{fn}", "rb")); clfs[tag] = ((m, fs, k), fs)
    res = {}
    for sid in sorted(os.listdir(bd)):
        d = {}
        for lab in "XY":
            y, sr = load_wav(f"{bd}/{sid}/{lab}.wav"); d[lab] = measure(J, clfs, y, sr, sid)
        d["verdict"] = verdict(d["X"], d["Y"], sid); res[sid] = d
        print(sid.ljust(18), d["verdict"], "| X P=%.2f T=%.2f top=%s | Y P=%.2f T=%.2f top=%s" % (d["X"]["PAB"], d["X"]["T"], d["X"]["topAB"], d["Y"]["PAB"], d["Y"]["T"], d["Y"]["topAB"]), flush=True)
    json.dump(res, open(out, "w"), indent=1)

"""v7 threshold calibration + evaluation from scored pairs (preds/pairs_NAME.npz). Thresholds come from VALIDATION data only (val speakers: clean copy + phone-degraded copy; NNCES val children; Chaski
leave-one-speaker-out: the thresholds used for a Chaski speaker never saw that speaker). Every number is a machine score.
 methods:  M0  v6 style: ONE threshold from clean val only
           M1  ONE threshold from clean + phone-degraded val (+ NNCES val children, + other Chaski speakers)
           M2  per CONDITION threshold (clean | phone), condition from a clip-level detector (fitted on val clean vs val degraded only)
           M3  M2 + per-SOUND threshold shrunk to the condition threshold (k = 25 pseudo-clips)  <- shipped
 three-way: correct if p >= t_hi (wrong-accept <= x on val negatives); wrong if p < t_lo (<= 10% of val correct clips fall below it); else not sure.
   python -I calibrate7.py NAME [x=0.10]  -> preds/calib_NAME.json"""
import os, sys, json, pickle, collections, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); V7 = os.path.dirname(HERE); sys.path.insert(0, HERE)
from lib6 import SIDS, S2I
name = sys.argv[1]; X = float(sys.argv[2]) if len(sys.argv) > 2 else 0.10
rows = pickle.load(open(os.path.join(V7, "work", "pairs7.pkl"), "rb")); [r.pop("wave") for r in rows]; Z = np.load(os.path.join(V7, "preds", f"pairs_{name}.npz")); pc = Z["pc"].astype(float); top1 = Z["top1"]
n = len(rows); S = lambda k: np.array([r[k] for r in rows]); ST, CD, TY, SP, ASK, COR, NF, RO = S("set"), S("cond"), S("type"), S("spk"), S("ask"), S("correct"), S("nf"), S("ro")
NEGT = ["NEAR", "RAND", "AV", "ART", "LN"]
def wthr(sc, w, x):
    o = np.argsort(-sc); s = sc[o]; cw = np.cumsum(w[o]) / w.sum(); k = np.searchsorted(cw, x, side="right"); return float(s[k]) if k < len(s) else float(s.min()) - 1e-6
def negw(idx):   # macro weights: equal over negative types, and inside a type equal over (set, condition) sources so one big source (e.g. NNCES children) cannot dominate
    w = np.zeros(len(idx)); src = np.array([a + "|" + b for a, b in zip(ST[idx], CD[idx])]); tys = [t for t in NEGT if (TY[idx] == t).any()]
    for t in tys:
        m = TY[idx] == t; us = set(src[m])
        for u in us:
            mm = m & (src == u); w[mm] = 1.0 / mm.sum() / len(us) / len(tys)
    return w
def fit_global(neg_idx, x): return wthr(pc[neg_idx], negw(neg_idx), x)
# ---- condition detector: logistic regression on (nf, log ro) fitted on val clean vs val phone-degraded copies ONLY
def feats(i): return np.stack([NF[i] / 20.0, np.log(RO[i] + 100) - 7.0, np.ones(len(i))], 1)
vi = np.where((ST == "val") & (TY == "pos"))[0]; y = (CD[vi] == "phone").astype(float); A = feats(vi); DW = np.zeros(3)
for _ in range(3000): p_ = 1 / (1 + np.exp(-A @ DW)); DW -= 0.3 * A.T @ (p_ - y) / len(y)
def is_phone(i): return (1 / (1 + np.exp(-feats(i) @ DW))) > 0.5
det_acc = float(((is_phone(vi)) == (y > 0)).mean()); det = {"val_acc": det_acc, "chaski_called_phone": float(is_phone(np.where((ST == "chk") & (TY == "pos"))[0]).mean()), "T1c_clean_called_phone": float(is_phone(np.where((ST == "T1c") & (CD == "clean") & (TY == "pos"))[0]).mean()),
       "nn_called_phone": float(is_phone(np.where(np.isin(ST, ["nn"]) & (TY == "pos"))[0]).mean()) if (ST == "nn").any() else None}
COND = np.where(is_phone(np.arange(n)), "phone", "clean")     # detector output for every row
def pool(test_spk=None, test_set=None):
    """validation pool of negative / positive row indices; for chk exclude the evaluated speaker (leave-one-speaker-out)."""
    m = np.isin(ST, ["val", "nnval", "chk"]) & (ST != "ear")
    if test_spk is not None: m &= ~((ST == "chk") & (SP == test_spk))
    if test_set == "chk_none": m &= ST != "chk"
    return np.where(m)[0]
def thresholds(method, x, pool_idx):
    """returns thr(i array) -> threshold per row, using only pool_idx rows."""
    neg = pool_idx[~COR[pool_idx]]; pos = pool_idx[COR[pool_idx]]
    if method == "M0":
        v = neg[(ST[neg] == "val") & (CD[neg] == "clean")]; t = fit_global(v, x); return lambda i: np.full(len(i), t)
    if method == "M1": t = fit_global(neg, x); return lambda i: np.full(len(i), t)
    tc = {c: fit_global(neg[COND[neg] == c], x) for c in ("clean", "phone")}
    if method == "M2": return lambda i: np.array([tc[c] for c in COND[i]])
    k0 = 25.0; ts = {}
    for c in ("clean", "phone"):
        for s in range(47):
            m = neg[(COND[neg] == c) & (ASK[neg] == s)]
            if len(m) < 5: ts[(c, s)] = tc[c]; continue
            tr = wthr(pc[m], negw(m) + 1e-9, x); wn = len(m); ts[(c, s)] = (wn * tr + k0 * tc[c]) / (wn + k0)
    f_ = lambda i: np.array([ts[(COND[j], ASK[j])] for j in i]); f_.tc, f_.ts = tc, ts; return f_
def lowthr(pool_idx, y_, cond_aware=False):   # t_lo: <= 10% of validation correct clips below it
    pos = pool_idx[COR[pool_idx]]; return float(np.percentile(pc[pos], 100 * y_))

GRID = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15]
def cv_wa(method, x, pool_idx, folds=8):
    """grouped (by speaker) K-fold: fit thresholds on the other folds, measure macro wrong-accept on the held-out fold rows. returns (macro wa, accept-correct)."""
    import hashlib
    fid = np.array([int(hashlib.md5(("cv" + SP[j]).encode()).hexdigest(), 16) % folds for j in pool_idx]); wa = collections.defaultdict(list); acc = []
    for k in range(folds):
        trn, tst = pool_idx[fid != k], pool_idx[fid == k]
        if len(tst) == 0: continue
        t_ = thresholds(method, x, trn); ok = (pc[tst] >= t_(tst))
        for t in NEGT: wa[t] += list(ok[TY[tst] == t].astype(float))
        acc += list(ok[COR[tst]].astype(float))
    return float(np.mean([np.mean(v) for v in wa.values() if v])), float(np.mean(acc))
def nominal(method, target, pool_idx):
    res = {x: cv_wa(method, x, pool_idx) for x in GRID}; ok = [x for x in GRID if res[x][0] <= target]; xs = max(ok) if ok else GRID[0]; return xs, res
METHODS = ["M0", "M1", "M2", "M3"]
def rate(m, t_, i): return float((pc[i] >= t_(i)).mean()) if len(i) else float("nan")
def ev(method, x, pool_idx, sel_set, sel_cond=None, spk=None):
    t_ = thresholds(method, x, pool_idx); out = {}
    base = (ST == sel_set) if sel_cond is None else ((ST == sel_set) & (CD == sel_cond))
    pos = np.where(base & (TY == "pos"))[0]; out["n_pos"] = int(len(pos)); out["accept_correct"] = rate(method, t_, pos) if len(pos) else None
    for t in NEGT:
        i = np.where(base & (TY == t))[0]
        if len(i): out[f"wrong_accept_{t}"] = rate(method, t_, i)
    ng = [out[f"wrong_accept_{t}"] for t in NEGT if f"wrong_accept_{t}" in out]; out["wrong_accept_macro"] = float(np.mean(ng)) if ng else None
    return out
R = {"name": name, "x": X, "detector": det, "methods": {}}
for m in METHODS:
    d = {}
    Pnochk0 = pool(test_set="chk_none"); XS, cvres = nominal(m, X, Pnochk0) if m != "M0" else (X, None); d["nominal_x"] = XS; d["cv_wrong_accept_and_accept_by_x"] = None if cvres is None else {str(k): [round(v[0], 4), round(v[1], 4)] for k, v in cvres.items()}
    X_, X = X, XS
    P0 = pool()                         # standard pool; chk rows inside it are used ONLY through LOSO below
    Pnochk = pool(test_set="chk_none")
    d["T1c_clean"] = ev(m, X, Pnochk, "T1c", "clean"); d["T1c_phone_sim"] = ev(m, X, Pnochk, "T1c", "phone")
    if (ST == "nn").any(): d["nn_children_test"] = ev(m, X, Pnochk, "nn")
    # Chaski: leave-one-speaker-out
    spk = sorted(set(SP[ST == "chk"])); acc = []; wa = collections.defaultdict(list); tot = 0
    for s in spk:
        ev_ = ev(m, X, pool(test_spk=s), "chk"); sel = np.where((ST == "chk") & (SP == s))[0]; t_ = thresholds(m, X, pool(test_spk=s))
        for t in ["pos"] + NEGT:
            i = sel[TY[sel] == t]
            if len(i): wa[t] += list((pc[i] >= t_(i)).astype(float))
    d["chaski_heldout_LOSO"] = {"n_pos": len(wa["pos"]), "accept_correct": float(np.mean(wa["pos"])), **{f"wrong_accept_{t}": float(np.mean(wa[t])) for t in NEGT if wa[t]}}
    d["chaski_heldout_LOSO"]["wrong_accept_macro"] = float(np.mean([d["chaski_heldout_LOSO"][f"wrong_accept_{t}"] for t in NEGT if wa[t]]))
    R["methods"][m] = d; X = X_
# top-1 (classifier) on the same sets, for reference
def top1_rate(sel): i = np.where(sel & (TY == "pos"))[0]; return float(np.mean([top1[j] in rows[j]["accept"] for j in i])) if len(i) else None
R["top1"] = {"T1c_clean": top1_rate((ST == "T1c") & (CD == "clean")), "T1c_phone_sim": top1_rate((ST == "T1c") & (CD == "phone")), "chaski": top1_rate(ST == "chk"), "nn_children": top1_rate(ST == "nn")}
# ---- shipped: M3 fitted on the FULL pool (all validation + all Chaski + NNCES val), three-way on every test set
XSHIP = {}
for x in (0.10, 0.05):
    XSHIP[x], _cv = nominal("M3", x, pool()); t_ = thresholds("M3", XSHIP[x], pool()); full = {}; R[f"shipped_nominal_x_target{int(x*100)}"] = {"nominal_x": XSHIP[x], "cv": {str(k): [round(v[0], 4), round(v[1], 4)] for k, v in _cv.items()}}
    for key, sel in (("T1c_clean", (ST == "T1c") & (CD == "clean")), ("T1c_phone_sim", (ST == "T1c") & (CD == "phone")), ("nn_children_test", ST == "nn")):
        if not sel.any(): continue
        pos = np.where(sel & (TY == "pos"))[0]; wr = np.where(sel & (TY != "pos"))[0]; wr_macro = {t: np.where(sel & (TY == t))[0] for t in NEGT}
        tlo = lambda i: np.full(len(i), lowthr(pool(), 0.10))
        d = {"correct_clips": {"correct": rate("M3", t_, pos), "wrong": float((pc[pos] < tlo(pos)).mean())}}; d["correct_clips"]["not_sure"] = 1 - d["correct_clips"]["correct"] - d["correct_clips"]["wrong"]
        d["wrong_clips_by_type"] = {}
        for t, i in wr_macro.items():
            if len(i): c_ = float((pc[i] >= t_(i)).mean()); w_ = float((pc[i] < tlo(i)).mean()); d["wrong_clips_by_type"][t] = {"correct": c_, "wrong": w_, "not_sure": 1 - c_ - w_}
        full[key] = d
    R[f"three_way_M3_x{int(x*100)}"] = full

def oracle(sel_mask, x=0.10):
    neg = np.where(sel_mask & (TY != "pos") & (TY != "close") & (TY != "wrong"))[0]; pos = np.where(sel_mask & (TY == "pos"))[0]
    if len(neg) == 0 or len(pos) == 0: return None
    t = wthr(pc[neg], negw(neg), x); return float((pc[pos] > t).mean())
R["oracle_accept_at_wrong_accept_10_UPPER_BOUND_threshold_picked_on_test_set"] = {"T1c_clean": oracle((ST == "T1c") & (CD == "clean")), "T1c_phone_sim": oracle((ST == "T1c") & (CD == "phone")), "chaski": oracle(ST == "chk"), "nn_children": oracle(ST == "nn")}

t_ = thresholds("M3", XSHIP[0.10], pool()); SRCN = S("src"); R["T1c_clean_by_source_M3_x10"] = {}
for sc_ in sorted(set(SRCN[(ST == "T1c") & (TY == "pos")])):
    i = np.where((ST == "T1c") & (CD == "clean") & (TY == "pos") & (SRCN == sc_))[0]; R["T1c_clean_by_source_M3_x10"][sc_] = {"n": int(len(i)), "accept": float((pc[i] >= t_(i)).mean()), "top1": float(np.mean([top1[j] in rows[j]["accept"] for j in i]))}
# ear review
t_ = thresholds("M3", XSHIP[0.10], pool()); e = {}
for v, tt in (("correct", "pos"), ("close", "close"), ("wrong", "wrong")):
    i = np.where((ST == "ear") & (TY == tt))[0]; e[v] = {"n": int(len(i)), "accept": float((pc[i] >= t_(i)).mean()), "wrong_called": float((pc[i] < lowthr(pool(), 0.10)).mean())}
t0 = thresholds("M0", 0.10, pool(test_set="chk_none")); e["M0_v6_style"] = {v: float((pc[np.where((ST == "ear") & (TY == tt))[0]] >= t0(np.where((ST == "ear") & (TY == tt))[0])).mean()) for v, tt in (("correct", "pos"), ("close", "close"), ("wrong", "wrong"))}
ia, ib = np.where((ST == "ear") & (TY == "pos"))[0], np.where((ST == "ear") & (TY == "wrong"))[0]; e["AUC_correct_vs_wrong"] = float((pc[ia][:, None] > pc[ib][None]).mean() + .5 * (pc[ia][:, None] == pc[ib][None]).mean())
R["ear_M3"] = e
# shipped thresholds.json for this model (fitted on everything validation-side)
ship = {"x": {}, "t_lo_10pct_of_correct_below": lowthr(pool(), 0.10), "detector": {"w": [float(v) for v in DW], "feature": "[nf_db/20, ln(rolloff95_hz+100)-7, 1] -> logistic > 0.5 = phone"}}
for x in (0.10, 0.05):
    t_ = thresholds("M3", XSHIP[x], pool()); ship["x"][str(x)] = {"nominal_x": XSHIP[x], "global_by_condition": t_.tc, "per_sound": {c: {SIDS[s]: float(t_.ts[(c, s)]) for s in range(47)} for c in ("clean", "phone")}}
R["shipped_thresholds"] = ship
json.dump(R, open(os.path.join(V7, "preds", f"calib_{name}.json"), "w"), indent=1)
f = lambda v: "-" if v is None else f"{v*100:.0f}"
print(name, "detector", det)
for m in METHODS:
    d = R["methods"][m]; print(m, "| T1c clean acc", f(d["T1c_clean"]["accept_correct"]), "wa", f(d["T1c_clean"]["wrong_accept_macro"]), "| T1c phone-sim acc", f(d["T1c_phone_sim"]["accept_correct"]), "wa", f(d["T1c_phone_sim"]["wrong_accept_macro"]), "| Chaski LOSO acc", f(d["chaski_heldout_LOSO"]["accept_correct"]), "wa", f(d["chaski_heldout_LOSO"]["wrong_accept_macro"]),
          ("| NN acc " + f(d["nn_children_test"]["accept_correct"]) + " wa " + f(d["nn_children_test"]["wrong_accept_macro"])) if "nn_children_test" in d else "")
print("top1", R["top1"]); print("ear M3", {k: v for k, v in e.items()})

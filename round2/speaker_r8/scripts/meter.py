"""Machine 'robotic meter' from the owner's round 4 ticks (188 rows). Logistic regression on a few measures, cross-validated by SOUND (all 4 rows of a sound stay in the same fold, so a sound's identity cannot leak), 
then applied to any clip set: score = predicted probability that the owner would tick 'robotic'. A MACHINE estimate trained on 188 rows from one listener: a progress meter, not the ear.
 python -I meter.py [set ...]      prints CV AUC of the feature sets and the mean meter score of the given sets (res/f_<set>.jsonl must have crest_f, hnr, h4 ...)"""
import json, os, sys, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
H = os.path.expanduser("~/kamal/phonics-model/round2/speaker_r8/res")
EAR = json.load(open(f"{H}/speaker_r4_review_2026-12-12.json"))["rows"]; SET = {"old_piper": "r4_oldpiper", "new_piper": "r4_piper", "old_tiny": "r4_oldtiny", "new_tiny": "r4_tiny"}
def load(k): return {r["sid"]: r for r in map(json.loads, open(f"{H}/f_{k}.jsonl"))}
REAL = {k: load(k) for k in ("real_human", "real_rc")}
def realv(sid, m):
    v = [REAL[k][sid][m] for k in REAL if sid in REAL[k] and np.isfinite(REAL[k][sid].get(m, np.nan))]; return float(np.mean(v)) if v else np.nan
def feats(r, sid):
    g = lambda m: r.get(m, np.nan) if r.get(m) is not None else np.nan
    f0r = realv(sid, "f0_std_c"); d = abs(np.log(g("f0_std_c") / f0r)) if np.isfinite(g("f0_std_c")) and np.isfinite(f0r) and g("f0_std_c") > 0 and f0r > 0 else np.nan
    return {"crest_f": g("crest_f"), "fine_f": g("fine_f"), "flux": g("flux"), "gv_t": g("gv_t"), "f0_micro_c": g("f0_micro_c"), "f0_res_c": g("f0_res_c"), "dist_f0_std": d, "hnr": g("hnr"), "h4": g("h4")}
SETS = {"A flatness only: crest_f": ["crest_f"], "B mel family: crest_f fine_f flux gv_t": ["crest_f", "fine_f", "flux", "gv_t"], "C pitch family: f0_micro f0_res dist_f0_std": ["f0_micro_c", "f0_res_c", "dist_f0_std"],
        "D buzz family: hnr h4": ["hnr", "h4"], "E B+C": ["crest_f", "fine_f", "flux", "gv_t", "f0_micro_c", "f0_res_c", "dist_f0_std"], "F all": ["crest_f", "fine_f", "flux", "gv_t", "f0_micro_c", "f0_res_c", "dist_f0_std", "hnr", "h4"], "G crest_f + dist_f0_std + h4": ["crest_f", "dist_f0_std", "h4"]}
X, y, grp, fam = [], [], [], []
for e in EAR:
    r = load(SET[e["model"]]).get(e["sid"]); X.append(feats(r, e["sid"])); y.append(int("robotic" in e["faults"])); grp.append(e["sid"]); fam.append("tiny" if "tiny" in e["model"] else "piper")
y = np.array(y); grp = np.array(grp); fam = np.array(fam)
def mat(rows, cols, med=None):
    A = np.array([[r[c] for c in cols] for r in rows], float); miss = np.isnan(A); med = np.nanmedian(A, 0) if med is None else med
    A = np.where(miss, med, A); return np.hstack([A, miss[:, [i for i in range(len(cols)) if miss[:, i].any() or True]].astype(float)]), med
def auc(s, yy):
    p, n = s[yy == 1], s[yy == 0]; return float(np.mean([(a > n).mean() + 0.5 * (a == n).mean() for a in p])) if len(p) and len(n) else np.nan
rng = np.random.default_rng(0); out = {}
print("| feature set | CV AUC all 188 | tiny | Piper | 95% CI (bootstrap over rows) |\n|---|---|---|---|---|")
for name, cols in SETS.items():
    sc = np.zeros(len(y))
    for tr, te in GroupKFold(10).split(np.zeros(len(y)), y, grp):
        Atr, med = mat([X[i] for i in tr], cols); Ate, _ = mat([X[i] for i in te], cols, med); ss = StandardScaler().fit(Atr)
        lr = LogisticRegression(C=0.5, max_iter=500).fit(ss.transform(Atr), y[tr]); sc[te] = lr.decision_function(ss.transform(Ate))
    bs = [auc(sc[ii], y[ii]) for ii in (rng.integers(0, len(y), len(y)) for _ in range(500))]; out[name] = auc(sc, y)
    print(f"| {name} | {auc(sc, y):.2f} | {auc(sc[fam=='tiny'], y[fam=='tiny']):.2f} | {auc(sc[fam=='piper'], y[fam=='piper']):.2f} | {np.nanpercentile(bs, 2.5):.2f}-{np.nanpercentile(bs, 97.5):.2f} |")
if len(sys.argv) > 1:
    name = "G crest_f + dist_f0_std + h4"; cols = SETS[name]; Atr, med = mat(X, cols); ss = StandardScaler().fit(Atr); lr = LogisticRegression(C=0.5, max_iter=500).fit(ss.transform(Atr), y)
    print(f"\nMeter = '{name}' fitted on all 188 rows. Mean predicted P(robotic tick) per set (47 sounds unless noted); the owner's actual round 4 tick rate was tiny 0.50, Piper 0.55 (both models, old+new).\n\n| set | n | meter mean P(robotic) | share of clips with P>0.5 |\n|---|---|---|---|")
    for k in sys.argv[1:]:
        rows = load(k); R_ = [feats(r, s) for s, r in rows.items()]; A, _ = mat(R_, cols, med); p = lr.predict_proba(ss.transform(A))[:, 1]; print(f"| {k} | {len(p)} | {p.mean():.2f} | {np.mean(p > 0.5):.2f} |")

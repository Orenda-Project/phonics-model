"""Local r6 robotic meter (MACHINE, relative only) for round 7 clip dirs. Same fit as table7.py (logistic on crest_f, dist_f0_std, h4; owner's 188 round-4 ticks), using local r6 f_*.jsonl.
 python3 meter_local.py label=dir [label=dir ...]   (dir holds <sid>.wav; for cs rows files are <src>_<sid>.wav)"""
import sys, os, json, numpy as np
R = "/home/oye/Documents/free_work/phonics-model/round2"; H6 = f"{R}/speaker_r6/res"
sys.path[:0] = [f"{R}/speaker_r6/scripts", f"{R}/speaker_r4/scripts"]
import measures6 as M, quality as Q
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
def jl(p): return [json.loads(l) for l in open(p)]
def fl(k): return {r["sid"]: r for r in jl(f"{H6}/f_{k}.jsonl")}
REAL = {k: fl(k) for k in ("real_human", "real_rc")}
def realv(sid, m):
    v = [REAL[k][sid][m] for k in REAL if sid in REAL[k] and REAL[k][sid].get(m) is not None and np.isfinite(REAL[k][sid][m])]; return float(np.mean(v)) if v else np.nan
def feats(r, sid):
    g = lambda m: r.get(m) if r.get(m) is not None else np.nan
    f0r = realv(sid, "f0_std_c"); d = abs(np.log(g("f0_std_c") / f0r)) if np.isfinite(g("f0_std_c")) and np.isfinite(f0r) and g("f0_std_c") > 0 and f0r > 0 else np.nan
    return [g("crest_f"), d, g("h4")]
EAR = json.load(open(f"{R}/reviews/speaker_r4_review_2026-12-12.json"))["rows"]; SET = {"old_piper": "r4_oldpiper", "new_piper": "r4_piper", "old_tiny": "r4_oldtiny", "new_tiny": "r4_tiny"}
FS = {k: fl(k) for k in set(SET.values())}
X = np.array([feats(FS[SET[e["model"]]][e["sid"]], e["sid"]) for e in EAR], float); y = np.array([int("robotic" in e["faults"]) for e in EAR]); med = np.nanmedian(X, 0)
def mat(A): A = np.array(A, float); m = np.isnan(A); return np.hstack([np.where(m, med, A), m.astype(float)])
ss = StandardScaler().fit(mat(X)); lr = LogisticRegression(C=0.5, max_iter=500).fit(ss.transform(mat(X)), y)
def meas(p):
    yy = M.rd(p); m = M.flat_measures(yy); m.update(M.pitch_measures(yy)); m["h4"] = Q.measure(yy)[4]; return m
if __name__ == "__main__":
    out = {}
    for a in sys.argv[1:]:
        lab, d = a.split("=", 1); rows = []; cr = []
        for f in sorted(os.listdir(d)):
            if not f.endswith(".wav"): continue
            sid = f[:-4].split("_", 1)[-1] if f.startswith(("human_", "readingcraft_")) else f[:-4]
            m = meas(f"{d}/{f}"); rows.append(feats(m, sid))
            r = realv(sid, "crest_f"); 
            if m.get("crest_f") and np.isfinite(r): cr.append(m["crest_f"] / r)
        P = lr.predict_proba(ss.transform(mat(rows)))[:, 1]; out[lab] = dict(n=len(rows), meter=float(P.mean()), crest_x_real=float(np.median(cr)) if cr else None); print(lab, out[lab], flush=True)
    json.dump(out, open(f"{R}/speaker_r7/res/meter_local_{os.environ.get('TAGM','x')}.json", "w"), indent=1)

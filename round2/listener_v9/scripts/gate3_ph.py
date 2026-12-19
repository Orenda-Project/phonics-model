"""Gate 3 (phone clean check): own S25 thresholds (fit on p7 pool, x=0.10, as shipped) applied to phone-ised CLEAN correct clips (t2_ph, cal_ph).
python -I gate3_ph.py MODEL=ONNX ...   (score variant 0 = prepare(), same as shipping)"""
import os, sys, pickle, json, numpy as np
sys.dont_write_bytecode = True
R = os.path.expanduser("~/kamal/phonics-model/round2"); V9 = R + "/listener_v9"; V7 = R + "/listener_v7"; T = V9 + "/t2"; sys.path.insert(0, V7 + "/export")
from listener_v4_features import prepare
import onnxruntime as ort
NEGT = ["NEAR", "RAND", "AV", "ART", "LN"]
M = pickle.load(open(T + "/meta_cache.pkl", "rb"))
def wthr(sc, w, x):
    o = np.argsort(-sc); s = sc[o]; cw = np.cumsum(w[o]) / w.sum(); k = np.searchsorted(cw, x, side="right"); return float(s[k]) if k < len(s) else float(s.min()) - 1e-6
class Pool:
    def __init__(s, pc):
        p = M["p7"]; s.ST, s.CD, s.TY, s.ASK, s.NF, s.RO = p["set"], p["cond"], p["type"], p["ask"].astype(int), p["nf"].astype(float), p["ro"].astype(float); s.COR = p["correct"].astype(bool); s.pc = pc.astype(float)
        vi = np.where((s.ST == "val") & (s.TY == "pos"))[0]; y = (s.CD[vi] == "phone").astype(float); A = s.feats(s.NF[vi], s.RO[vi]); s.DW = np.zeros(3)
        for _ in range(3000): p_ = 1 / (1 + np.exp(-A @ s.DW)); s.DW -= 0.3 * A.T @ (p_ - y) / len(y)
        s.COND = np.where(s.is_phone(s.NF, s.RO), "phone", "clean")
    @staticmethod
    def feats(nf, ro): return np.stack([nf / 20.0, np.log(ro + 100) - 7.0, np.ones(len(nf))], 1)
    def is_phone(s, nf, ro): return (1 / (1 + np.exp(-s.feats(nf, ro) @ s.DW))) > 0.5
    def negw(s, idx):
        w = np.zeros(len(idx)); src = np.array([a + "|" + b for a, b in zip(s.ST[idx], s.CD[idx])]); tys = [t for t in NEGT if (s.TY[idx] == t).any()]
        for t in tys:
            m = s.TY[idx] == t; us = set(src[m])
            for u in us: mm = m & (src == u); w[mm] = 1.0 / mm.sum() / len(us) / len(tys)
        return w
    def fit(s, x=0.10, k0=25.0):
        neg = np.where(~s.COR & np.isin(s.TY, NEGT))[0]
        tc = {c: wthr(s.pc[neg[s.COND[neg] == c]], s.negw(neg[s.COND[neg] == c]), x) for c in ("clean", "phone")}; ts = {}
        for c in ("clean", "phone"):
            for a in range(47):
                m = neg[(s.COND[neg] == c) & (s.ASK[neg] == a)]
                if len(m) < 5: ts[(c, a)] = tc[c]; continue
                tr = wthr(s.pc[m], s.negw(m) + 1e-9, x); wn = len(m); ts[(c, a)] = (wn * tr + k0 * tc[c]) / (wn + k0)
        return ts
sets = {s: pickle.load(open(f"{T}/{s}_rows.pkl", "rb")) for s in ("t2_ph", "cal_ph")}
res = {}
for kv in sys.argv[1:]:
    name, path = kv.split("="); so = ort.SessionOptions(); so.intra_op_num_threads = 1; sess = ort.InferenceSession(path, so)
    pc7 = np.load(f"{T}/preds/{name}__p7.npz")["pc"][:, 0]; P = Pool(pc7); ts = P.fit(); out = {}
    for s, rows in sets.items():
        pc = np.array([sess.run(None, {"logmel": prepare(r["wave"])[None, None], "sid": np.array([r["ask"]], np.int64)})[1][0] for r in rows], float)
        nf = np.array([r["nf"] for r in rows], float); ro = np.array([r["ro"] for r in rows], float); cond = np.where(P.is_phone(nf, ro), "phone", "clean")
        thr = np.array([ts[(c, int(r["ask"]))] for c, r in zip(cond, rows)]); ok = pc >= thr
        for i, r in enumerate(rows): out.setdefault(s, []).append((r["stratum"], r["type"], bool(r["correct"]), bool(ok[i]), r["spk"], r["id"]))
    res[name] = out
pickle.dump(res, open(V9 + "/logs/gate3_ph_raw.pkl", "wb"))
import collections
def rate(rr, f): x = [r for r in rr if f(r)]; return (100 * np.mean([r[3] for r in x]), len(x)) if x else (None, 0)
names = list(res)
for s in ("t2_ph", "cal_ph", "both"):
    for strat in (None, "ph_t1c", "ph_chk_vc"):
        line = []
        for n in names:
            rr = (res[n]["t2_ph"] + res[n]["cal_ph"]) if s == "both" else res[n][s]
            a, k = rate(rr, lambda r: r[2] and r[1] == "pos" and (strat is None or r[0] == strat)); line.append(f"{n} {a if a is None else round(a,1)} (n={k})")
        print(s, strat, " | ".join(line))
# wrong accept on AV / SCHWA of phone-ised rows (info)
for n in names:
    c = collections.defaultdict(list)
    for r in res[n]["t2_ph"] + res[n]["cal_ph"]:
        c[r[1]].append(r[3])
    print(n, {k: (round(100 * np.mean(v), 1), len(v)) for k, v in c.items()})

"""Analyse scored T2 / CAL / p7 (see score_t2.py, build_t2.py).   python -I analyze_t2.py [MODEL ...]   (default: X1 F v10a teacher_v6)  -> prints tables, writes t2/ANALYSIS.json
Thresholds are ALWAYS fitted on the calibration side (pairs7 val + nnval rows [p7], optionally + CAL rows made from VAL-speaker voice conversions) and then applied to T2 unchanged.
Methods (x = target wrong-accept on calibration negatives, macro over negative types, as calibrate7.py):
  G   one global threshold      C   one per condition (clean | phone, detector fitted on val)      S(k)  per condition AND per sound, shrunk to the condition threshold with k pseudo-clips (k=25 is the shipped M3)
TTA: mean of the verifier probability over variants {0..4} (score_t2.py); thresholds are refitted on the TTA scores of the calibration rows.
Confidence intervals: 95% bootstrap over SPEAKERS (clusters), 2000 resamples; the fitted thresholds are not resampled."""
import os, sys, json, pickle, collections, numpy as np
R = os.path.expanduser("~/kamal/phonics-model/round2"); V9 = R + "/listener_v9"; V7 = R + "/listener_v7"; T = V9 + "/t2"
models = sys.argv[1:] or ["X1", "F", "v10a", "teacher_v6"]
NEGT = ["NEAR", "RAND", "AV", "ART", "LN"]; NEGT2 = NEGT + ["SCHWA"]
cache = T + "/meta_cache.pkl"
if not os.path.exists(cache):
    M = {}
    for s, f in (("t2", T + "/t2_rows.pkl"), ("cal", T + "/cal_rows.pkl"), ("p7", V7 + "/work/pairs7.pkl")):
        rows = pickle.load(open(f, "rb"))
        if s == "p7": rows = [r for r in rows if r["set"] in ("val", "nnval")]
        M[s] = {k: np.array([r.get(k, "") for r in rows]) for k in ("set", "cond", "type", "ask", "correct", "spk", "nf", "ro", "stratum", "src")}; M[s]["n"] = len(rows); del rows
    pickle.dump(M, open(cache, "wb"))
M = pickle.load(open(cache, "rb"))
def wthr(sc, w, x):
    o = np.argsort(-sc); s = sc[o]; cw = np.cumsum(w[o]) / w.sum(); k = np.searchsorted(cw, x, side="right"); return float(s[k]) if k < len(s) else float(s.min()) - 1e-6
class Pool:
    def __init__(s, parts, pcs):   # parts: names of meta sets, pcs: matching score arrays
        g = lambda k: np.concatenate([M[p][k] for p in parts]); s.ST, s.CD, s.TY, s.ASK, s.NF, s.RO = g("set"), g("cond"), g("type"), g("ask").astype(int), g("nf").astype(float), g("ro").astype(float); s.COR = g("correct").astype(bool); s.pc = np.concatenate(pcs).astype(float)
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
    def fit(s, method, x, k0=25.0):
        neg = np.where(~s.COR & np.isin(s.TY, NEGT))[0]
        if method == "G": t = wthr(s.pc[neg], s.negw(neg), x); return lambda cond, ask: np.full(len(ask), t)
        tc = {c: wthr(s.pc[neg[s.COND[neg] == c]], s.negw(neg[s.COND[neg] == c]), x) for c in ("clean", "phone")}
        if method == "C": return lambda cond, ask: np.array([tc[c] for c in cond])
        ts = {}
        for c in ("clean", "phone"):
            for a in range(47):
                m = neg[(s.COND[neg] == c) & (s.ASK[neg] == a)]
                if len(m) < 5: ts[(c, a)] = tc[c]; continue
                tr = wthr(s.pc[m], s.negw(m) + 1e-9, x); wn = len(m); ts[(c, a)] = (wn * tr + k0 * tc[c]) / (wn + k0)
        return lambda cond, ask: np.array([ts[(c, a)] for c, a in zip(cond, ask)])
def score(name, sset, variants, how="mean"):
    z = np.load(f"{T}/preds/{name}__{sset}.npz")["pc"][:, variants]
    if len(variants) == 1: return z[:, 0]
    if how == "logit": l = np.log(np.clip(z, 1e-6, 1 - 1e-6) / (1 - np.clip(z, 1e-6, 1 - 1e-6))); return 1 / (1 + np.exp(-l.mean(1)))
    return z.mean(1)
T2 = M["t2"]; TY2 = T2["type"]; ST2 = T2["stratum"]; CD2 = T2["cond"]; ASK2 = T2["ask"].astype(int); SP2 = T2["spk"]; COR2 = T2["correct"].astype(bool)
def metrics(ok, idx=None):
    """ok = accept decision for every T2 row. returns accept on positives, macro wrong-accept over negative types"""
    sel = np.ones(len(ok), bool) if idx is None else idx
    pos = sel & (TY2 == "pos"); out = {"acc": float(ok[pos].mean()) if pos.any() else None}
    wa = {t: float(ok[sel & (TY2 == t)].mean()) for t in NEGT2 if (sel & (TY2 == t)).any()}; out["wa_by_type"] = wa; out["wa"] = float(np.mean(list(wa.values()))) if wa else None; return out
spk_u = sorted(set(SP2)); sidx = {s: i for i, s in enumerate(spk_u)}; CL = np.array([sidx[s] for s in SP2]); rng = np.random.default_rng(5)
def boot(ok, B=2000, idx=None):
    sel = np.ones(len(ok), bool) if idx is None else idx
    P = np.zeros((len(spk_u), 2)); N = np.zeros((len(spk_u), len(NEGT2), 2))   # pos [hit, n]; neg per type [hit, n]
    for c in range(len(spk_u)):
        m = sel & (CL == c); p = m & (TY2 == "pos"); P[c] = (ok[p].sum(), p.sum())
        for j, t in enumerate(NEGT2): q = m & (TY2 == t); N[c, j] = (ok[q].sum(), q.sum())
    A, W = [], []
    for _ in range(B):
        b = rng.integers(0, len(spk_u), len(spk_u)); p = P[b].sum(0); n = N[b].sum(0)
        if p[1] == 0: continue
        A.append(p[0] / p[1]); r = [n[j, 0] / n[j, 1] for j in range(len(NEGT2)) if n[j, 1] > 0]; W.append(np.mean(r))
    return [float(np.percentile(A, 2.5)), float(np.percentile(A, 97.5))], [float(np.percentile(W, 2.5)), float(np.percentile(W, 97.5))]
def accept_at_wa(sc, target=0.10, idx=None):
    """ORACLE (threshold picked on T2): accept at macro WA = target by one global threshold; model-vs-model comparison free of calibration luck."""
    sel = np.ones(len(sc), bool) if idx is None else idx; grid = np.unique(np.quantile(sc[sel], np.linspace(0, 1, 801))); best = (None, None)
    lo, hi = 0, len(grid) - 1
    while lo < hi:   # smallest threshold with wa <= target (wa decreases with threshold)
        mid = (lo + hi) // 2; wa = metrics(sc >= grid[mid], sel)["wa"]
        if wa <= target: hi = mid
        else: lo = mid + 1
    ok = sc >= grid[lo]; return metrics(ok, sel)
def per_sound_wa(ok):
    r = []
    for a in range(47):
        m = (ASK2 == a) & (TY2 != "pos") & ~COR2
        if m.sum() >= 20: r.append(float(ok[m].mean()))
    return dict(n_sounds=len(r), frac_over_10=float(np.mean(np.array(r) > 0.10)), frac_over_15=float(np.mean(np.array(r) > 0.15)), max=float(max(r)), p90=float(np.percentile(r, 90)))
OUT = {}; f = lambda v: "-" if v is None else f"{100*v:.1f}"
def run(name, variants, how, parts, x=0.10, tag=""):
    pcs = [score(name, p, variants, how) for p in parts]; pool = Pool(["p7" if p == "p7" else "cal" for p in parts], pcs); sc2 = score(name, "t2", variants, how); res = {}
    cond2 = np.where(pool.is_phone(T2["nf"].astype(float), T2["ro"].astype(float)), "phone", "clean")
    for meth, k in (("G", 0), ("C", 0), ("S0", 0.0), ("S5", 5.0), ("S25", 25.0), ("S100", 100.0)):
        thr = pool.fit("G" if meth == "G" else ("C" if meth == "C" else "S"), x, k0=k if meth.startswith("S") else 25.0)
        ok = sc2 >= thr(cond2, ASK2); m = metrics(ok); ci = boot(ok); m["acc_ci"], m["wa_ci"] = ci; m["per_sound_wa"] = per_sound_wa(ok)
        m["subsets"] = {n: metrics(ok, s) for n, s in SUBSETS.items()}
        lo, hi = 0.003, 0.6   # x-matched: the nominal x for which T2 macro wrong-accept = 10% (threshold SHAPE comparison free of calibration luck; picks x on T2, so an upper bound)
        for _ in range(14):
            mid = (lo + hi) / 2; t_ = pool.fit("G" if meth == "G" else ("C" if meth == "C" else "S"), mid, k0=k if meth.startswith("S") else 25.0); mm = metrics(sc2 >= t_(cond2, ASK2))
            if mm["wa"] > 0.10: hi = mid
            else: lo = mid
        t_ = pool.fit("G" if meth == "G" else ("C" if meth == "C" else "S"), lo, k0=k if meth.startswith("S") else 25.0); okm = sc2 >= t_(cond2, ASK2); mm = metrics(okm); m["matched"] = dict(x=lo, acc=mm["acc"], wa=mm["wa"], acc_ci=boot(okm, 600)[0], per_sound_wa=per_sound_wa(okm))
        res[meth] = m
    res["oracle_acc_at_wa10"] = accept_at_wa(sc2)["acc"]
    return res
SUBSETS = {"t1c_clean": (ST2 == "t1c") & (CD2 == "clean"), "t1c_phone": (ST2 == "t1c") & (CD2 == "phone"), "hil_test": ST2 == "hil_test", "chk": ST2 == "chk", "chk_vc": ST2 == "chk_vc", "all_clean": CD2 == "clean", "all_phone": CD2 == "phone"}
if __name__ == "__main__":
    for name in models:
        teacher = name.startswith("teacher"); OUT[name] = {}
        confs = [("base", [0], "mean", ["p7"])] if teacher else [("base", [0], "mean", ["p7"]), ("base+cal", [0], "mean", ["p7", "cal"]), ("TTA3", [0, 1, 2], "mean", ["p7"]), ("TTA5", [0, 1, 2, 3, 4], "mean", ["p7"]), ("TTA5+cal", [0, 1, 2, 3, 4], "mean", ["p7", "cal"]), ("TTA5logit", [0, 1, 2, 3, 4], "logit", ["p7"]), ("crop3", [0, 3, 4], "mean", ["p7"])]
        for tag, var, how, parts in confs:
            r = run(name, var, how, parts); OUT[name][tag] = r
            print(f"\n== {name} | {tag} | pool {'+'.join(parts)} | calibrated at x=0.10 | oracle accept at T2 WA 10%: {f(r['oracle_acc_at_wa10'])}")
            for meth in ("G", "C", "S0", "S5", "S25", "S100"):
                m = r[meth]; ps = m["per_sound_wa"]; print(f"  {meth:5s} accept {f(m['acc'])} [{f(m['acc_ci'][0])}-{f(m['acc_ci'][1])}]  wrong-accept {f(m['wa'])} [{f(m['wa_ci'][0])}-{f(m['wa_ci'][1])}]  by type " + " ".join(f"{t}:{f(v)}" for t, v in m["wa_by_type"].items()) + f" | sounds with WA>10%: {f(ps['frac_over_10'])}% (>15%: {f(ps['frac_over_15'])}%, worst {f(ps['max'])})")
                mt = m["matched"]; print(f"        x-matched to T2 WA 10%: nominal x {mt['x']:.3f} accept {f(mt['acc'])} [{f(mt['acc_ci'][0])}-{f(mt['acc_ci'][1])}] sounds>10%: {f(mt['per_sound_wa']['frac_over_10'])}% >15%: {f(mt['per_sound_wa']['frac_over_15'])}%")
            if tag == "base": print("  subsets (S25 as shipped): " + " | ".join(f"{n} acc {f(v['acc'])} wa {f(v['wa'])}" for n, v in r["S25"]["subsets"].items()))
    json.dump(OUT, open(T + "/ANALYSIS.json", "w"), indent=1)

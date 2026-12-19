"""X1 alone vs X1 + added-vowel detector vs teacher, on T2.   (2026-12-19)   python -I analyze_av.py DETECTOR [LISTENER=X1] [--neg2]
Rule: for a CONSONANT ask the clip is accepted only if the listener says correct (threshold t) AND p(vowel) < d; vowel asks skip the detector.  Implemented as a score: sc = pc if (vowel ask or pv < d) else 0, so the listener threshold is still one number.
d is fitted on the CALIBRATION side only (pairs7 val+nnval + CAL rows): the d that maximises the accept of correct clips when the listener threshold is set for 10% macro wrong-accept on that pool (fit negatives incl. SCHWA).  T2 is never used for d.
Reports (analyze_t2 definitions): oracle accept at T2 macro wrong-accept 10% (threshold picked on T2), the per-type wrong-accept at that point, the same at the X1 oracle accept, and the shipped-style calibrated S25 numbers.  Bootstrap over 51 speakers, 2000 resamples (oracle threshold re-picked inside every resample)."""
import os, sys, json, numpy as np
sys.argv = [sys.argv[0]] + [x for x in sys.argv[1:]]
det = sys.argv[1]; lis = sys.argv[2] if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else "X1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import analyze_t2 as A
SIDS = json.load(open(A.V7 + "/export/sids.json")); CONS = np.array([s.startswith(("stop", "cons", "digraph", "extra")) for s in SIDS])
def pvs(s): return np.load(f"{A.T}/preds/AV_{det}__{s}.npz")["pv"]
iscons = {s: CONS[A.M[s]["ask"].astype(int)] for s in ("t2", "cal", "p7")}
pc = {s: A.score(lis, s, [0]) for s in ("t2", "cal", "p7")}; pv = {s: pvs(s) for s in ("t2", "cal", "p7")}
FITSETS = ["p7", "cal"]
if os.environ.get("CALPH"):   # re-fit d also on phone-ised copies of the clean CAL rows (VAL speakers; build_ph.py), never T2
    import pickle
    rows = pickle.load(open(A.T + "/cal_ph_rows.pkl", "rb")); A.M["calph"] = {k: np.array([r.get(k, "") for r in rows]) for k in ("set", "cond", "type", "ask", "correct", "spk", "nf", "ro", "stratum", "src")}; A.M["calph"]["n"] = len(rows)
    pc["calph"] = np.load(f"{A.T}/preds/X1__cal_ph.npz")["pc"][:, 0]; pv["calph"] = np.load(f"{A.T}/preds/AV_{det}__cal_ph.npz")["pv"]; iscons["calph"] = CONS[A.M["calph"]["ask"].astype(int)]; FITSETS.append("calph")
def comb(s, d): return np.where(iscons[s] & (pv[s] >= d), 0.0, pc[s])
# ---- fit d on the calibration side
A.NEGT = A.NEGT2   # the cal rows carry SCHWA negatives; the detector is fitted against them too (cal only)
pool = A.Pool(FITSETS, [pc[k] for k in FITSETS])
def cal_accept(d):
    sc = np.concatenate([comb(k, d) for k in FITSETS]); pool.pc = sc.astype(float); thr = pool.fit("G", 0.10)(pool.COND, pool.ASK)
    ok = sc >= thr; pos = pool.TY == "pos"; return float(ok[pos].mean())
grid = [1.01] + [float(q) for q in np.quantile(np.concatenate([pv[k][iscons[k]] for k in FITSETS]), np.linspace(0.30, 0.99, 70))]
cal_acc = [(d, cal_accept(d)) for d in grid]; d_best = max(cal_acc, key=lambda t: t[1])[0]
print(f"cal accept at 10% cal-WA (G): no detector {cal_acc[0][1]*100:.1f}  best d={d_best:.3f} -> {max(a for _, a in cal_acc)*100:.1f}")
A.NEGT = ["NEAR", "RAND", "AV", "ART", "LN"]
# ---- T2
sc_x1 = pc["t2"]; sc_c = comb("t2", d_best); sc_t = A.score("teacher_v6", "t2", [0]) if os.path.exists(f"{A.T}/preds/teacher_v6__t2.npz") else None
systems = {"X1": sc_x1, "X1+det": sc_c}
if sc_t is not None: systems["teacher_v6"] = sc_t
TYP = A.NEGT2; T = np.stack([(A.TY2 == t) for t in TYP], 0).astype(np.float64); POS = (A.TY2 == "pos").astype(np.float64)
def curve(sc):
    g = np.unique(np.quantile(sc, np.linspace(0, 1, 500))); ok = (sc[None, :] >= g[:, None]); return g, ok
def eval_w(ok, w):   # ok [G, n] bool; w [n] row weights -> acc [G], wa [G, types], macro [G] (macro over the types present in the weighted rows)
    okf = ok.astype(np.float64); acc = okf @ (w * POS) / max((w * POS).sum(), 1e-9); sw = [(w * T[j]).sum() for j in range(len(TYP))]
    wa = np.stack([okf @ (w * T[j]) / max(sw[j], 1e-9) for j in range(len(TYP))], 1); pres = [j for j in range(len(TYP)) if sw[j] > 0]; return acc, wa, wa[:, pres].mean(1)
def pick10(macro): i = np.where(macro <= 0.10)[0]; return int(i[0]) if len(i) else len(macro) - 1
def pick_acc(acc, target): i = np.where(acc >= target)[0]; return int(i[-1]) if len(i) else 0   # largest threshold that still reaches the accept
cur = {k: curve(v) for k, v in systems.items()}
rng = np.random.default_rng(3); ncl = len(A.spk_u)
def block(mask, label, B=2000):
    """oracle accept at macro WA 10% over the rows in `mask` (threshold re-picked inside every bootstrap resample), WA by type, paired delta, and WA at X1's accept."""
    w1 = mask.astype(np.float64); res = {}
    draws = [rng.integers(0, ncl, ncl) for _ in range(B)]; CNT = [np.bincount(b, minlength=ncl)[A.CL].astype(np.float64) * w1 for b in draws]
    for k, (g, ok) in cur.items():
        acc, wa, mac = eval_w(ok, w1); i = pick10(mac); res[k] = dict(acc=acc[i], wa=wa[i], mac=mac[i], i=i)
    x1_target = res["X1"]["acc"]
    for k, (g, ok) in cur.items():
        acc, wa, mac = eval_w(ok, w1); j = pick_acc(acc, x1_target); res[k].update(m_acc=acc[j], m_wa=wa[j], m_mac=mac[j], j=j)
    boots = {k: dict(acc=[], wa=[], macc=[], mwa=[]) for k in cur}; dacc = []
    for b in range(B):
        w = CNT[b]; row = {}
        for k, (g, ok) in cur.items():
            acc, wa, mac = eval_w(ok, w); i = pick10(mac); boots[k]["acc"].append(acc[i]); boots[k]["wa"].append(wa[i]); row[k] = acc[i]; j = res[k]["j"]; boots[k]["macc"].append(acc[j]); boots[k]["mwa"].append(wa[j])
        dacc.append(row["X1+det"] - row["X1"])
    ci = lambda v: (np.percentile(v, 2.5), np.percentile(v, 97.5)); tys = [j for j, t in enumerate(TYP) if (T[j] * w1).sum() > 0]
    print(f"\n==== {label}: ORACLE (threshold picked on T2 for macro wrong-accept 10%; listener {lis}; detector {det}, d={d_best:.3f} fitted on cal; speaker bootstrap 95% CI, B={B})")
    print(f"{'system':12s} {'accept':>22s}  " + "  ".join(f"{TYP[j]:>14s}" for j in tys))
    for k in cur:
        r = res[k]; a = ci(boots[k]["acc"]); wc = np.array(boots[k]["wa"])
        print(f"{k:12s} {r['acc']*100:6.1f} [{a[0]*100:4.1f}-{a[1]*100:4.1f}]  " + "  ".join(f"{r['wa'][j]*100:5.1f}[{np.percentile(wc[:, j], 2.5)*100:4.1f}-{np.percentile(wc[:, j], 97.5)*100:4.1f}]" for j in tys))
    lo, hi = ci(dacc); print(f"paired delta accept X1+det - X1: {np.mean(dacc)*100:+.1f} [{lo*100:+.1f}, {hi*100:+.1f}]  (point {(res['X1+det']['acc']-res['X1']['acc'])*100:+.1f})")
    print(f"-- same accept = X1 oracle accept {x1_target*100:.1f}: wrong-accept by type")
    for k in cur:
        r = res[k]; wc = np.array(boots[k]["mwa"]); print(f"{k:12s} accept {r['m_acc']*100:5.1f}  macroWA {r['m_mac']*100:5.1f}  " + "  ".join(f"{TYP[j]}:{r['m_wa'][j]*100:5.1f}[{np.percentile(wc[:, j], 2.5)*100:4.1f}-{np.percentile(wc[:, j], 97.5)*100:4.1f}]" for j in tys))
    av, sc_ = TYP.index("AV"), TYP.index("SCHWA")
    if (T[av] * w1).sum() > 0: print(f"AV wrong-accept ratio X1+det/X1 at same accept: {res['X1+det']['m_wa'][av]/res['X1']['m_wa'][av]:.2f}; SCHWA {res['X1+det']['m_wa'][sc_]/res['X1']['m_wa'][sc_]:.2f}")
    return res
f = A.f; blocks = {}
blocks["all"] = block(np.ones(len(A.TY2), bool), "ALL T2 rows (the metric as specified)")
blocks["consonant asks"] = block(iscons["t2"], "T2, CONSONANT asks only (detector active on every row), 51 speakers", B=800)
blocks["no chk"] = block(A.ST2 != "chk", "T2 without the Chaski (chk) stratum", B=800)
# detector diagnostics on T2 consonant asks
m = iscons["t2"]; pos = m & (A.TY2 == "pos"); print("\ndetector on T2 consonant asks: flagged (p>=d) correct clips %.1f%%  AV %.1f%%  SCHWA %.1f%%  NEAR %.1f%%  ART %.1f%%  RAND %.1f%%" % tuple(100 * (pv["t2"][m & (A.TY2 == t)] >= d_best).mean() for t in ("pos", "AV", "SCHWA", "NEAR", "ART", "RAND")))
for s_, nm in ((A.ST2 == "t1c", "t1c"), (A.ST2 == "chk", "chk"), (A.ST2 == "chk_vc", "chk_vc")):
    print(f"  {nm}: flagged correct {100*(pv['t2'][pos & s_] >= d_best).mean():.1f}% (n={int((pos & s_).sum())})  AV {100*(pv['t2'][m & s_ & (A.TY2=='AV')] >= d_best).mean() if (m & s_ & (A.TY2=='AV')).any() else float('nan'):.1f}%  SCHWA {100*(pv['t2'][m & s_ & (A.TY2=='SCHWA')] >= d_best).mean() if (m & s_ & (A.TY2=='SCHWA')).any() else float('nan'):.1f}%")
# ---- calibrated (shipped-style S25, thresholds from the calibration side, x=0.10)
print("\nCALIBRATED (S25, p7 pool, x=0.10; threshold NOT picked on T2)")
for k, sc in systems.items():
    if k == "X1+det":
        pcs = [comb("p7", d_best)]
        sc2 = sc
    elif k == "X1": pcs = [pc["p7"]]; sc2 = sc
    else: pcs = [A.score("teacher_v6", "p7", [0])]; sc2 = sc
    pl = A.Pool(["p7"], pcs); cond2 = np.where(pl.is_phone(A.T2["nf"].astype(float), A.T2["ro"].astype(float)), "phone", "clean"); ok = sc2 >= pl.fit("S", 0.10, k0=25.0)(cond2, A.ASK2); mm = A.metrics(ok); a_, w_ = A.boot(ok, 600)
    print(f"{k:12s} accept {f(mm['acc'])} [{f(a_[0])}-{f(a_[1])}] wrong-accept {f(mm['wa'])} [{f(w_[0])}-{f(w_[1])}] " + " ".join(f"{t}:{f(v)}" for t, v in mm["wa_by_type"].items()))
json.dump(dict(d=d_best, listener=lis, detector=det, oracle={b: {k: dict(acc=float(r["acc"]), wa=[float(x) for x in r["wa"]]) for k, r in rr.items()} for b, rr in blocks.items()}, types=TYP, cal_accept_curve=cal_acc), open(f"{A.T}/AV_{det}_{lis}{os.environ.get('CALPH', '') and '_ph'}.json", "w"), indent=1)

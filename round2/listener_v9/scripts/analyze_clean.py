"""HONEST scoring for the clean listener (12-21).   python -I analyze_clean.py NAME[=THRSRC] ...     (needs t2/preds/NAME__t2.npz and NAME__cdev.npz from score_t2.py)
Thresholds are fitted ONLY on the clean dev pool (clean/cdev_rows.pkl: 10 allow-listed adult VCTK dev speakers; no child rows, no T2 speaker), method = shipped M3 of calibrate7.py:
per condition (clean | phone, detector fitted on dev) and per sound, shrunk with k = 25; nominal x chosen by leave-speakers-out CV on dev for a 10% (and 5%) macro wrong accept. Then applied to T2 UNCHANGED.
NAME=ship (e.g. td5b=ship) also reports the model with its own packaged thresholds (listener_v7/preds/calib_NAME_3mb.json; for td5b these were fitted on a pool that holds NNCES children: comparison only).
Reported per model: T2 accept on all 1037 positives AND on the 897 left when the 140 Chaski clips the phone recogniser hears a vowel in (real 'muh', labelled correct in T2) are removed; macro wrong accept by type;
real-muh accept (those 140; lower is better) and natural-clean accept; ORACLE accept at 10% T2 wrong accept (threshold picked on T2: upper bound, comparison only). CI = 95% bootstrap over T2 speakers.
Writes clean/ANALYSIS_CLEAN.json and listener_v7/preds/calib_NAME_cd_3mb.json (shipped_thresholds from the dev pool; gb_g3.py and the package read it)."""
import os, sys, json, pickle, hashlib, collections, numpy as np
R = os.path.expanduser("~/kamal/phonics-model/round2"); V9 = R + "/listener_v9"; V7 = R + "/listener_v7"; T = V9 + "/t2"; C = V9 + "/clean"
SIDS = json.load(open(V7 + "/export/sids.json")); NEGT = ["NEAR", "RAND", "AV", "ART", "LN"]; NEGT2 = NEGT + ["SCHWA"]
POOL = os.environ.get("CDEV", "cdev")   # cdev = current dev pool (round 4: with the 313 human-approved cut-outs); cdevv2 = the pool cls2 was calibrated on
M2 = pickle.load(open(T + "/meta_cache.pkl", "rb"))["t2"]; MD = pickle.load(open(C + ("/cdev_meta.pkl" if POOL == "cdev" else "/cdev_meta_v2.pkl"), "rb"))
assert set(MD["src"]) == {"vctk_dev"} and not (set(MD["spk"]) & set(M2["spk"])), "dev pool must be allow-listed VCTK dev speakers, disjoint from T2"
TY2, ST2, ASK2, SP2 = M2["type"], M2["stratum"], M2["ask"].astype(int), M2["spk"]; N2 = len(TY2)
G = np.array([""] * N2, dtype=object)
for l in open(T + "/natural_av_set.tsv"): p = l.rstrip("\n").split("\t"); G[int(p[0])] = p[6]
NOVC = ST2 != "chk_vc"   # critic objection 3 (12-21): T2's chk_vc stratum (42 positives, 294 rows) is Chaski clips voice-converted INTO VCTK voices, six of them clean TRAIN speakers: not speaker-disjoint for the clean model. Reported apart.
MUH = (G == "NAT_VOWEL"); NATC = np.isin(G, ["NAT_CLEAN", "NAT_CLEAN_strict"]); POS = TY2 == "pos"; POS897 = POS & ~MUH; assert MUH.sum() == 140 and POS.sum() == 1037
def wthr(sc, w, x):
    o = np.argsort(-sc); s = sc[o]; cw = np.cumsum(w[o]) / w.sum(); k = np.searchsorted(cw, x, side="right"); return float(s[k]) if k < len(s) else float(s.min()) - 1e-6
def feats(nf, ro): return np.stack([nf.astype(float) / 20.0, np.log(ro.astype(float) + 100) - 7.0, np.ones(len(nf))], 1)
class Dev:
    def __init__(s, pc):
        s.pc = pc.astype(float); s.TY, s.CD, s.ASK, s.SP, s.COR = MD["type"], MD["cond"], MD["ask"].astype(int), MD["spk"], MD["correct"].astype(bool)
        vi = np.where(s.TY == "pos")[0]; y = (s.CD[vi] == "phone").astype(float); A = feats(MD["nf"][vi], MD["ro"][vi]); s.DW = np.zeros(3)
        for _ in range(3000): p_ = 1 / (1 + np.exp(-A @ s.DW)); s.DW -= 0.3 * A.T @ (p_ - y) / len(y)
        s.COND = np.where(s.is_phone(MD["nf"], MD["ro"]), "phone", "clean"); s.det_acc = float((s.COND[vi] == s.CD[vi]).mean())
    def is_phone(s, nf, ro): return (1 / (1 + np.exp(-feats(nf, ro) @ s.DW))) > 0.5
    def negw(s, idx):
        w = np.zeros(len(idx)); tys = [t for t in NEGT if (s.TY[idx] == t).any()]
        for t in tys:
            m = s.TY[idx] == t; us = set(s.CD[idx][m])
            for u in us: mm = m & (s.CD[idx] == u); w[mm] = 1.0 / mm.sum() / len(us) / len(tys)
        return w
    def fit(s, x, idx=None, k0=25.0):
        idx = np.arange(len(s.pc)) if idx is None else idx; neg = idx[~s.COR[idx]]; tc = {}; ts = {}
        for c in ("clean", "phone"):
            m = neg[s.COND[neg] == c]; tc[c] = wthr(s.pc[m], s.negw(m), x)
            for a in range(47):
                q = m[s.ASK[m] == a]
                if len(q) < 5: ts[(c, a)] = tc[c]; continue
                ts[(c, a)] = (len(q) * wthr(s.pc[q], s.negw(q) + 1e-9, x) + k0 * tc[c]) / (len(q) + k0)
        return tc, ts
    def cv(s, x):   # leave-two-speakers-out: macro wrong accept and accept on the held-out speakers
        spk = sorted(set(s.SP)); wa = collections.defaultdict(list); acc = []
        for k in range(0, len(spk), 2):
            te = np.isin(s.SP, spk[k:k + 2]); tc, ts = s.fit(x, np.where(~te)[0]); i = np.where(te)[0]; ok = s.pc[i] >= np.array([ts[(c, a)] for c, a in zip(s.COND[i], s.ASK[i])])
            for t in NEGT: wa[t] += list(ok[s.TY[i] == t].astype(float))
            acc += list(ok[s.COR[i]].astype(float))
        return float(np.mean([np.mean(v) for v in wa.values() if v])), float(np.mean(acc))
    def nominal(s, target):
        grid = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08, 0.10, 0.12, 0.15]; res = {x: s.cv(x) for x in grid}; ok = [x for x in grid if res[x][0] <= target]; return (max(ok) if ok else grid[0]), res
    def ship(s):
        out = {"x": {}, "t_lo_10pct_of_correct_below": float(np.percentile(s.pc[s.COR], 10)), "detector": {"w": [float(v) for v in s.DW], "feature": "[nf_db/20, ln(rolloff95_hz+100)-7, 1] -> logistic > 0.5 = phone"},
               "fitted_on": "clean dev pool: 10 adult VCTK dev speakers (CC BY 4.0), listener_v9/clean/cdev_rows.pkl; no child speech, no T2 speaker", "cv": {}}
        for tg in (0.10, 0.05):
            xs, res = s.nominal(tg); tc, ts = s.fit(xs); out["x"][str(tg)] = {"nominal_x": xs, "global_by_condition": tc, "per_sound": {c: {SIDS[a]: float(ts[(c, a)]) for a in range(47)} for c in ("clean", "phone")}}
            out["cv"][str(tg)] = {str(k): [round(v[0], 4), round(v[1], 4)] for k, v in res.items()}
        return out
def metrics(ok, sel=None):
    sel = np.ones(N2, bool) if sel is None else sel; wa = {t: float(ok[sel & (TY2 == t)].mean()) for t in NEGT2 if (sel & (TY2 == t)).any()}
    return {"acc_all": float(ok[sel & POS].mean()) if (sel & POS).any() else None, "acc_897": float(ok[sel & POS897].mean()) if (sel & POS897).any() else None, "wa": float(np.mean(list(wa.values()))) if wa else None, "wa_by_type": wa}
spk_u = sorted(set(SP2)); CL = np.array([spk_u.index(s) for s in SP2]); BR = np.random.default_rng(5).integers(0, len(spk_u), (2000, len(spk_u)))
def boot(ok, mask):
    P = np.zeros((len(spk_u), 2))
    for c in range(len(spk_u)): m = mask & (CL == c); P[c] = (ok[m].sum(), m.sum())
    v = [P[b].sum(0) for b in BR]; v = [a / n for a, n in v if n > 0]; return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
def oracle(sc, posmask):
    """accept on posmask at the single global threshold that gives 10% macro wrong accept ON T2 (upper bound)."""
    grid = np.unique(np.quantile(sc, np.linspace(0, 1, 801))); lo, hi = 0, len(grid) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if metrics(sc >= grid[mid])["wa"] <= 0.10: hi = mid
        else: lo = mid + 1
    return float((sc >= grid[lo])[posmask].mean())
def apply(sh, sc, target="0.1"):
    dw = np.array(sh["detector"]["w"]); cond = np.where((1 / (1 + np.exp(-feats(M2["nf"], M2["ro"]) @ dw))) > 0.5, "phone", "clean"); ps = sh["x"][target]["per_sound"]
    return sc >= np.array([ps[c][SIDS[a]] for c, a in zip(cond, ASK2)])
SUB = {"t1c_clean": (ST2 == "t1c") & (M2["cond"] == "clean"), "t1c_phone": (ST2 == "t1c") & (M2["cond"] == "phone"), "hil_test": ST2 == "hil_test", "chk": ST2 == "chk", "chk_vc": ST2 == "chk_vc"}
f = lambda v: "-" if v is None else f"{100*v:.1f}"
OUTF = C + "/ANALYSIS_CLEAN.json"; OUT = json.load(open(OUTF)) if os.path.exists(OUTF) else {}
for arg in sys.argv[1:]:
    name, mode = (arg.split("=") + ["cdev"])[:2]; sc = np.load(f"{T}/preds/{name}__t2.npz")["pc"][:, 0].astype(float); res = {}
    if mode == "ship": sh = json.load(open(f"{V7}/preds/calib_{name}_3mb.json"))["shipped_thresholds"]; tag = name + " [own packaged thresholds]"
    else:
        dev = Dev(np.load(f"{T}/preds/{name}__{POOL}.npz")["pc"][:, 0]); sh = dev.ship(); tag = name + " [thresholds from clean dev]"
        json.dump({"name": name, "shipped_thresholds": sh, "detector_dev_acc": dev.det_acc}, open(f"{V7}/preds/calib_{name}_{'cd' if POOL == 'cdev' else POOL}_3mb.json", "w"), indent=1)
        res["dev"] = {"nominal_x": sh["x"]["0.1"]["nominal_x"], "cv_wa_acc_at_nominal": sh["cv"]["0.1"][str(sh["x"]["0.1"]["nominal_x"])], "detector_acc": dev.det_acc}
    for tg in ("0.1", "0.05"):
        ok = apply(sh, sc, tg); m = metrics(ok); m["acc_all_ci"] = boot(ok, POS); m["acc_897_ci"] = boot(ok, POS897); m["real_muh_accept"] = float(ok[MUH].mean()); m["real_muh_ci"] = boot(ok, MUH); m["natural_clean_accept"] = float(ok[NATC].mean())
        m["acc_855_noVC"] = float(ok[POS897 & NOVC].mean()); m["acc_855_noVC_ci"] = boot(ok, POS897 & NOVC); m["wa_noVC"] = metrics(ok, NOVC)["wa"]; m["acc_t1c_real_isolated"] = float(ok[POS & (ST2 == "t1c")].mean()); m["wa_t1c"] = metrics(ok, ST2 == "t1c")["wa"]
        m["per_sound_897"] = {SIDS[k]: [int(ok[POS897 & (ASK2 == k)].sum()), int((POS897 & (ASK2 == k)).sum())] for k in range(47) if (POS897 & (ASK2 == k)).any()}
        m["consonant_pos_897"] = float(ok[POS897 & np.array([SIDS[a].startswith(("stop", "cons", "digraph", "extra")) for a in ASK2])].mean()); m["subsets"] = {k: metrics(ok, v) for k, v in SUB.items()}; res["x" + tg] = m
    res["oracle_acc_all_at_T2_wa10"] = oracle(sc, POS); res["oracle_acc_897_at_T2_wa10"] = oracle(sc, POS897); OUT[name + ("|ship" if mode == "ship" else "|" + POOL)] = res
    m = res["x0.1"]; print(f"\n== {tag}" + (f" | dev nominal x {res['dev']['nominal_x']} (dev CV wrong-accept, accept: {res['dev']['cv_wa_acc_at_nominal']}), detector {res['dev']['detector_acc']:.2f}" if "dev" in res else ""))
    print(f"  T2 accept all 1037: {f(m['acc_all'])} [{f(m['acc_all_ci'][0])}-{f(m['acc_all_ci'][1])}] | on 897 (no real-muh): {f(m['acc_897'])} [{f(m['acc_897_ci'][0])}-{f(m['acc_897_ci'][1])}] | consonants (897 part) {f(m['consonant_pos_897'])}")
    print(f"  without the voice-converted chk_vc stratum: accept on 855: {f(m['acc_855_noVC'])} [{f(m['acc_855_noVC_ci'][0])}-{f(m['acc_855_noVC_ci'][1])}] wrong accept {f(m['wa_noVC'])} | T1c real isolated clips (2 speakers, n=152): accept {f(m['acc_t1c_real_isolated'])} wrong accept {f(m['wa_t1c'])}")
    print(f"  wrong accept macro {f(m['wa'])} | " + " ".join(f"{t}:{f(v)}" for t, v in m["wa_by_type"].items()))
    print(f"  real-muh accept (140 Chaski clips, lower is better): {f(m['real_muh_accept'])} [{f(m['real_muh_ci'][0])}-{f(m['real_muh_ci'][1])}] | natural clean accept (n=30): {f(m['natural_clean_accept'])}")
    print(f"  ORACLE (threshold picked on T2, upper bound): all {f(res['oracle_acc_all_at_T2_wa10'])} | 897: {f(res['oracle_acc_897_at_T2_wa10'])}")
    print("  per sound (T2, 897): " + " ".join(f"{k}:{v[0]}/{v[1]}" for k, v in m["per_sound_897"].items() if k in ("short-i", "short-u", "short-a", "short-e", "short-o", "digraph-th-quiet", "schwa", "aw-au", "long-oo")))
    print("  subsets: " + " | ".join(f"{k} acc {f(v['acc_all'])} wa {f(v['wa'])}" for k, v in m["subsets"].items()))
json.dump(OUT, open(OUTF, "w"), indent=1)

"""listener v4: full honest evaluation of a model (T1, T2, T2conv, T3, held-out-speaker phones, children). Thresholds come from the validation pool only."""
import os, sys, json, numpy as np, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v4lib import *
from evalsets import *

_CACHE = {}
def get_sets(packs):
    if "S" not in _CACHE:
        S, items, near = eval_clips(); _CACHE["S"], _CACHE["items"], _CACHE["near"] = S, items, near
        ph = {}
        ph["val_iso"] = phone_eval_set(packs, "val", "iso", 4000, 1)
        ph["test_iso_all"] = phone_eval_set(packs, "test", "iso", 9000, 2)
        ph["test_ctx_all"] = phone_eval_set(packs, "test", "ctx", 6000, 3)
        ph["test_iso_child"] = phone_eval_set(packs, "test", "iso", 6000, 4, groups=["child"])
        ph["test_ctx_child"] = phone_eval_set(packs, "test", "ctx", 4000, 5, groups=["child"])
        ph["test_iso_adult_so"] = phone_eval_set([p for p in packs if p.idx and p.idx[0]["src"] == "so762"], "test", "iso", 4000, 6, groups=["adult"])
        ph["test_iso_cp"] = phone_eval_set([p for p in packs if p.idx and p.idx[0]["src"] == "cp"], "test", "iso", 4000, 7) if any(p.idx and p.idx[0]["src"] == "cp" for p in packs) else None
        _CACHE["ph"] = {k: v for k, v in ph.items() if v is not None}
    return _CACHE["S"], _CACHE["items"], _CACHE["near"], _CACHE["ph"]

def full_eval(model, packs, tag="", save=None):
    S, items, near, ph = get_sets(packs)
    P = {k: predict(model, [w for _, w in v]) for k, v in S.items() if v}
    Y = {k: np.array([it["y"] for it, _ in v]) for k, v in S.items() if v}
    ID = {k: [it["id"] for it, _ in v] for k, v in S.items() if v}
    PH = {k: (predict(model, v[0]), v[1], v[2]) for k, v in ph.items()}
    id2p = {}
    for k in ("T1", "T2", "VALreal"):
        for i, r in zip(ID[k], P[k]): id2p[i] = r
    rng = np.random.default_rng(11)
    partner = {k: np.array([S2I[near_of(SIDS[y], rng)] for y in v[1]]) for k, v in ph.items()}
    ws = []
    for r_, it in zip(P["VALneg"], [it for it, _ in S["VALneg"]]): ws.append(r_[it["intended"]])
    nv = [n for n in near if n["role"] == "calib" and n["src"] in id2p]
    for n in nv: ws.append(id2p[n["src"]][n["intended"]])
    n_real = len(ws)
    Pv, yv, _ = PH["val_iso"]; sv = Pv[np.arange(len(yv)), partner["val_iso"]]
    wh = np.array([0.5 / n_real] * n_real + [0.5 / len(sv)] * len(sv)); ws = np.array(list(ws) + list(sv))
    t_h = {x: wthr(ws, wh, x) for x in (0.10, 0.05)}
    w3, w3t = [], []
    for r_, it in zip(P["T3neg"], [it for it, _ in S["T3neg"]]): w3.append(r_[it["intended"]]); w3t.append(it["method"])
    for n in near:
        if n["role"] == "T3": w3.append(id2p[n["src"]][n["intended"]]); w3t.append("near_miss")
    w3, w3t = np.array(w3), np.array(w3t)
    R = {"tag": tag, "thresholds_val": t_h, "n_val_wrong": int(len(ws)), "n_val_wrong_real_type": int(n_real), "T3": {"n": int(len(w3)), "by_type": {k: int((w3t == k).sum()) for k in sorted(set(w3t))}}}
    t1, t3 = topk(P["T1"], Y["T1"]); t2, t23 = topk(P["T2"], Y["T2"]); tc, tc3 = topk(P["T2conv"], Y["T2conv"])
    cs1 = P["T1"][np.arange(len(Y["T1"])), Y["T1"]]; cs2 = P["T2"][np.arange(len(Y["T2"])), Y["T2"]]
    R["T1"] = {"n": int(len(cs1)), "top1": float(t1.mean()), "top1_ci": boot(lambda i: t1[i].mean(), len(t1)), "top3": float(t3.mean()), "top3_ci": boot(lambda i: t3[i].mean(), len(t3))}
    R["T2"] = {"n": int(len(cs2)), "top1": float(t2.mean()), "top3": float(t23.mean())}; R["T2conv"] = {"n": int(len(tc)), "top1": float(tc.mean()), "top3": float(tc3.mean())}
    v1, v3 = topk(P["VALreal"], Y["VALreal"]); R["VALreal"] = {"n": int(len(v1)), "top1": float(v1.mean()), "top3": float(v3.mean())}
    pv1, pv3 = topk(Pv, yv); R["VALphones_iso"] = {"n": int(len(yv)), "top1": float(pv1.mean()), "top3": float(pv3.mean())}
    R["verify_T1"] = {}
    for x in (0.10, 0.05):
        srt = np.sort(w3); k = int(np.floor(x * len(w3)))
        for mode, t in (("honest", t_h[x]), ("tuned_on_T1_T3", float(srt[len(w3) - k - 1]))):
            R["verify_T1"][f"{mode}@{int(x*100)}"] = {"t": t, "accept_correct_T1": float((cs1 > t).mean()), "ac_ci": boot(lambda i: (cs1[i] > t).mean(), len(cs1)), "accept_correct_T2": float((cs2 > t).mean()),
                "accept_wrong_T3": float((w3 > t).mean()), "aw_ci": boot(lambda i: (w3[i] > t).mean(), len(w3)), "aw_by_type": {k_: float((w3[w3t == k_] > t).mean()) for k_ in sorted(set(w3t))}}
    R["phones"] = {}
    for k, (Pk, yk, mk) in PH.items():
        a1, a3 = topk(Pk, yk); c = Pk[np.arange(len(yk)), yk]; wp = Pk[np.arange(len(yk)), partner[k]]
        d = {"n": int(len(yk)), "speakers": int(len({m["spk"] for m in mk})), "top1": float(a1.mean()), "top1_ci": boot(lambda i: a1[i].mean(), len(a1), 200), "top3": float(a3.mean())}
        for x in (0.10, 0.05): d[f"accept_correct@{int(x*100)}"] = float((c > t_h[x]).mean()); d[f"accept_nearmiss@{int(x*100)}"] = float((wp > t_h[x]).mean())
        R["phones"][k] = d
    def confs(P_, y_, top=12):
        c = collections.Counter(); pr = P_[:, :47].argmax(1)
        for a, b in zip(y_, pr):
            if a != b: c[(SIDS[a], SIDS[b])] += 1
        return [[a, b, n] for (a, b), n in c.most_common(top)]
    R["conf_T1"] = confs(P["T1"], Y["T1"]); R["conf_child_iso"] = confs(PH["test_iso_child"][0], PH["test_iso_child"][1])
    def per(P_, y_):
        pr = P_[:, :47].argmax(1); return {SIDS[k]: [int((y_ == k).sum()), float((pr[y_ == k] == k).mean())] for k in range(47) if (y_ == k).sum()}
    R["per_sound_T1"] = per(P["T1"], Y["T1"]); R["per_sound_child_iso"] = per(PH["test_iso_child"][0], PH["test_iso_child"][1])
    if save: np.savez(save, **{f"P_{k}": v for k, v in P.items()}, **{f"Y_{k}": v for k, v in Y.items()}, **{f"PH_{k}": v[0] for k, v in PH.items()}, **{f"PHY_{k}": v[1] for k, v in PH.items()}, w3=w3, w3t=w3t)
    return R

def brief(R):
    v = R["verify_T1"]
    s = (f"{R['tag']}: T1 top1 {R['T1']['top1']*100:.0f}% top3 {R['T1']['top3']*100:.0f}% | AC@10 honest {v['honest@10']['accept_correct_T1']*100:.0f}% (AW {v['honest@10']['accept_wrong_T3']*100:.0f}%) "
         f"AC@5 {v['honest@5']['accept_correct_T1']*100:.0f}% | VALreal {R['VALreal']['top1']*100:.0f}% VALph {R['VALphones_iso']['top1']*100:.0f}%")
    for k in ("test_iso_all", "test_iso_child", "test_ctx_child"):
        if k in R["phones"]: s += f" | {k} {R['phones'][k]['top1']*100:.0f}/{R['phones'][k]['top3']*100:.0f}"
    return s

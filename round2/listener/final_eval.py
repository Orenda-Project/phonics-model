"""Round 2 listener: after run_listener.py grids. Per arm: pick the best (encoder, layer, head) on cross-validation, refit on all training rows
(3 seeds averaged), evaluate on T1, T2, T2conv, T3 with bootstrap intervals, write results.json + best model heads.
   python final_eval.py [--arms real_only real_conv real_aug_ctrl]"""
import os, sys, json, glob
sys.dont_write_bytecode = True
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from lib import *
import run_listener as RL
from run_listener import info, near, rows_for, clean_rows
ENCS = [os.path.basename(p)[5:-5] for p in glob.glob(os.path.join(HERE, "grid_*.json"))]
grids = {e: json.load(open(os.path.join(HERE, f"grid_{e}.json"))) for e in ENCS}
FIXED = os.environ.get("FIXED"); SUF = ("_fixed_" + FIXED.replace(":", "_")) if FIXED else ""
res = {"encoders_tried": ENCS, "arms": {}, "fixed": FIXED}
def idx_info(idx):
    ids = [i for i, a in idx]
    lab = np.array([info[i]["label"] if i in info else -1 for i in ids]); fold = np.array([(info[i]["fold"] if (i in info and info[i]["fold"] is not None) else -1) for i in ids])
    return ids, lab, fold
store = {}
for arm in RL.ARMS:
    if FIXED:   # same (encoder, layer, head) for every arm: a clean ablation
        enc, layer, hk = FIXED.split(":"); layer = int(layer)
        b = [g for g in grids[enc][arm]["grid"] if g["layer"] == layer and g["head"] == hk][0]
    else:
        cand = [(grids[e][arm]["best"]["oof_ac10"], grids[e][arm]["best"]["oof_top1"], e) for e in ENCS]
        _, _, enc = max(cand)
        b = grids[enc][arm]["best"]; layer, hk = b["layer"], b["head"]
    E, idx = load_emb(enc); ids, lab, fold = idx_info(idx)
    id2row = {i: r for r, (i, a) in enumerate(idx) if a == 0 and i in info}
    tr_all = rows_for(arm, idx)
    # honest calibration: out-of-fold
    real_oof = clean_rows(idx, lambda m: m["kind"] == "real" and m["role"] == "train")
    val_rows = clean_rows(idx, lambda m: m["role"] == "val")
    P_oof = np.zeros((len(idx), 48), np.float32); P_val = np.zeros((len(val_rows), 48), np.float32)
    for f in range(4):
        tr = tr_all[fold[tr_all] != f]; te = real_oof[fold[real_oof] == f]
        h = Head(hk, seed=f).fit(feat(E, tr, layer), lab[tr]); P_oof[te] = h.proba(feat(E, te, layer)); P_val += h.proba(feat(E, val_rows, layer)) / 4
    cs_oof = P_oof[real_oof, lab[real_oof]]
    near_c = [n for n in near if n["role"] == "calib"]
    ws_oof = np.concatenate([[P_oof[id2row[n["src"]]][n["intended"]] for n in near_c], P_val[np.arange(len(val_rows)), [info[ids[r]]["intended"] for r in val_rows]]])
    t_h = {x: thr_for(ws_oof, x) for x in (0.10, 0.05)}
    t_low = float(np.quantile(cs_oof, 0.05))  # 'wrong' verdict below this: at most 5% of correct OOF clips are called wrong
    # final models
    heads = [Head(hk, seed=s).fit(feat(E, tr_all, layer), lab[tr_all]) for s in range(3)]
    allrows = np.array([r for r, (i, a) in enumerate(idx) if i in info])   # clean AND augmented rows: the aug rows' probabilities are the teacher's soft targets for the tiny model
    P = np.zeros((len(idx), 48), np.float32)
    Xc = feat(E, allrows, layer)
    P[allrows] = np.mean([h.proba(Xc) for h in heads], 0)
    T1 = clean_rows(idx, lambda m: m["role"] == "T1"); T2 = clean_rows(idx, lambda m: m["role"] == "T2"); T2c = clean_rows(idx, lambda m: m["role"] == "T2conv")
    def tk(rows):
        y = lab[rows]; o = np.argsort(-P[rows][:, :47], 1)
        return (o[:, 0] == y), (o[:, :3] == y[:, None]).any(1)
    t1_1, t1_3 = tk(T1); t2_1, t2_3 = tk(T2); t2c_1, t2c_3 = tk(T2c)
    cs1 = P[T1, lab[T1]]; cs2 = P[T2, lab[T2]]
    # wrong set T3
    w_rows = clean_rows(idx, lambda m: m["role"] == "T3" and m["kind"] == "neg")
    wtype = [info[ids[r]]["method"] for r in w_rows] + ["near_miss"] * 0
    ws = [P[r][info[ids[r]]["intended"]] for r in w_rows]
    near_t = [n for n in near if n["role"] == "T3"]
    ws += [P[id2row[n["src"]]][n["intended"]] for n in near_t]; wtype += ["near_miss"] * len(near_t)
    ws = np.array(ws); wtype = np.array(wtype)
    r = {"encoder": enc, "layer": layer, "head": hk, "oof_ac10": b["oof_ac10"], "oof_top1": b["oof_top1"], "n_train_rows": int(len(tr_all)),
         "T1": {"n": int(len(T1)), "top1": float(t1_1.mean()), "top1_ci": boot(lambda i: t1_1[i].mean(), len(T1)), "top3": float(t1_3.mean()), "top3_ci": boot(lambda i: t1_3[i].mean(), len(T1))},
         "T2": {"n": int(len(T2)), "top1": float(t2_1.mean()), "top1_ci": boot(lambda i: t2_1[i].mean(), len(T2)), "top3": float(t2_3.mean()), "top3_ci": boot(lambda i: t2_3[i].mean(), len(T2))},
         "T2conv": {"n": int(len(T2c)), "top1": float(t2c_1.mean()), "top3": float(t2c_3.mean())},
         "T3": {"n": int(len(ws)), "by_type": {k: int((wtype == k).sum()) for k in sorted(set(wtype))}}, "verify": {}}
    for x in (0.10, 0.05):
        for mode, t in (("honest", t_h[x]), ("tuned_on_T1T3", thr_for(ws, x - 1e-6))):
            a1, w = ac_aw(cs1, ws, t); a2, _ = ac_aw(cs2, ws, t)
            r["verify"][f"{mode}@{int(x*100)}"] = {"t": t, "accept_correct_T1": a1, "ac_T1_ci": boot(lambda i: (cs1[i] > t).mean(), len(cs1)),
                "accept_correct_T2": a2, "accept_wrong": w, "aw_ci": boot(lambda i: (ws[i] > t).mean(), len(ws)),
                "aw_by_type": {k: float((ws[wtype == k] > t).mean()) for k in sorted(set(wtype))},
                "T1_called_wrong": float((cs1 < t_low).mean()), "T1_not_sure": float(((cs1 <= t) & (cs1 >= t_low)).mean())}
    r["t_low_wrong_below"] = t_low
    # confusions (T1+T2): true -> predicted, counts
    conf = {}
    for rows in (T1, T2):
        for rr in rows:
            y = lab[rr]; p = int(P[rr][:47].argmax())
            if p != y: conf[(SIDS[y], SIDS[p])] = conf.get((SIDS[y], SIDS[p]), 0) + 1
    r["confusions"] = [[a, b_, n] for (a, b_), n in sorted(conf.items(), key=lambda x: -x[1])[:25]]
    per = {}
    for rr in T1:
        per.setdefault(SIDS[lab[rr]], []).append(float(P[rr][:47].argmax() == lab[rr]))
    r["per_sound_T1_top1"] = {k: float(np.mean(v)) for k, v in per.items()}
    res["arms"][arm] = r
    store[arm] = dict(cs1=cs1, ws=ws, wtype=wtype, t1_1=t1_1, t_h=t_h)
    import torch
    torch.save({"enc": enc, "layer": layer, "heads": [h.state() for h in heads], "sids": SIDS, "t_honest": t_h, "t_low": t_low}, os.path.join(HERE, f"model_{arm}{SUF}.pt"))
    np.savez(os.path.join(HERE, f"probs_{arm}{SUF}.npz"), P=P, ids=np.array(ids), aug=np.array([a for i, a in idx]), enc=enc)
    print(arm, enc, layer, hk, "T1 top1", r["T1"]["top1"], "AC@10 honest", r["verify"]["honest@10"]["accept_correct_T1"], flush=True)
# paired bootstrap: real_conv minus real_only on T1 (same clips)
d = {}
a, b = store["real_conv"], store["real_only"]
n = len(a["t1_1"]); rng = np.random.default_rng(1)
for key, fa, fb in (("top1", a["t1_1"].astype(float), b["t1_1"].astype(float)),
                    ("ac10_honest", (a["cs1"] > a["t_h"][0.10]).astype(float), (b["cs1"] > b["t_h"][0.10]).astype(float)),
                    ("ac5_honest", (a["cs1"] > a["t_h"][0.05]).astype(float), (b["cs1"] > b["t_h"][0.05]).astype(float))):
    diffs = [ (fa[i] - fb[i]).mean() for i in (rng.integers(0, n, n) for _ in range(2000))]
    d[key] = {"diff": float((fa - fb).mean()), "ci": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]}
res["conv_minus_real_T1"] = d
json.dump(res, open(os.path.join(HERE, f"results{SUF}.json"), "w"), indent=1)

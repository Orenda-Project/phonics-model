"""Round 2 listener v3, frozen encoders + small head. Three arms with the SAME test sets:
   real_only      real clips (+ light augmentation) + negatives
   real_conv      real + converted clips + negatives
   real_aug_ctrl  real only, but augmented until it has as many rows as real_conv (control: is it the data or just more rows?)
Config (encoder, layer, head) is chosen PER ARM on cross-validation by speaker lineage (never on the test sets).
Verification score = p(intended sound). accept if score > t. t is set (a) honestly on out-of-fold data (calib) and (b) on T1+T3 itself (as asked; optimistic).
   python run_listener.py ENC [ENC ...]    -> results_<ENC>.json (+ final probabilities) ;  python run_listener.py report -> results.json"""
import os, sys, json, itertools, time
sys.dont_write_bytecode = True
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from lib import *

info, near = load_meta()
LAYERS = [3, 5, 7, 9, 11]
HEADS = ["lr", "mlp"]
ARMS = ["real_only", "real_conv", "real_aug_ctrl"]

def rows_for(arm, idx):
    sel = []
    for r, (i, a) in enumerate(idx):
        m = info.get(i)
        if m is None or m["role"] in ("T1", "T2", "T2conv", "T3", "excl_T1src", "excl", "val", "calib"): continue
        if m["kind"] == "neg":
            if a <= 4: sel.append(r)
        elif m["kind"] == "real":
            if (arm == "real_aug_ctrl" and a <= 16) or (arm != "real_aug_ctrl" and a <= 4): sel.append(r)
        elif m["kind"] == "converted":
            if arm == "real_conv" and a <= 4: sel.append(r)
    return np.array(sel)

def clean_rows(idx, pred):
    return np.array([r for r, (i, a) in enumerate(idx) if a == 0 and i in info and pred(info[i])])

def scores_from(P, rid, near_rows, id2row):
    """-> p_int for near-miss rows (clean source clip, opposite sound)."""
    return np.array([P[id2row[n["src"]]][n["intended"]] for n in near_rows])

def run_enc(enc):
    E, idx = load_emb(enc)
    id2row = {i: r for r, (i, a) in enumerate(idx) if a == 0 and i in info}
    ids_arr = [i for i, a in idx]
    lab = np.array([info[i]["label"] if i in info else -1 for i in ids_arr])
    fold = np.array([(info[i]["fold"] if (i in info and info[i]["fold"] is not None) else -1) for i in ids_arr])
    out = {}
    val_rows = clean_rows(idx, lambda m: m["role"] == "val")
    real_oof_rows = clean_rows(idx, lambda m: m["kind"] == "real" and m["role"] == "train")
    near_calib = [n for n in near if n["role"] == "calib"]
    for arm in ARMS:
        tr_all = rows_for(arm, idx)
        best = None
        for layer, hk in itertools.product(LAYERS, HEADS):
            X = feat(E, np.arange(len(idx)), layer) if False else None
            Xall = None
            P_oof = np.zeros((len(idx), 48), np.float32); P_val = np.zeros((len(val_rows), 48), np.float32)
            for f in range(4):
                tr = tr_all[~((fold[tr_all] == f))]
                te = real_oof_rows[fold[real_oof_rows] == f]
                h = Head(hk, seed=f).fit(feat(E, tr, layer), lab[tr])
                P_oof[te] = h.proba(feat(E, te, layer)); P_val += h.proba(feat(E, val_rows, layer)) / 4
            c = P_oof[real_oof_rows]; y = lab[real_oof_rows]
            top1 = float((c.argmax(1)[:] == y).mean())
            cs = c[np.arange(len(c)), y]
            ws = np.concatenate([scores_from(P_oof, None, near_calib, id2row), P_val[np.arange(len(val_rows)), [info[ids_arr[r]]["intended"] for r in val_rows]]])
            t10 = thr_for(ws, 0.10); ac10 = float((cs > t10).mean())
            rec = {"layer": layer, "head": hk, "oof_top1": top1, "oof_ac10": ac10}
            print(enc, arm, layer, hk, round(top1, 3), round(ac10, 3), flush=True)
            if best is None or (ac10, top1) > (best["oof_ac10"], best["oof_top1"]): best = rec
            out.setdefault(arm, {}).setdefault("grid", []).append(rec)
        out[arm]["best"] = best
    json.dump(out, open(os.path.join(HERE, f"grid_{enc}.json"), "w"), indent=1)

if __name__ == "__main__":
    for e in sys.argv[1:]:
        run_enc(e)

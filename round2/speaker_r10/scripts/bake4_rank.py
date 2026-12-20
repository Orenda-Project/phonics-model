"""Join feats (npz parts) with the human-trained classifiers. usage as module: load(prefix_glob) -> DataFrame-like list of dicts with PA, PB, PAB (P of the target sound), peakw (w token), vt_x, vt_t."""
import sys, os, glob, json, pickle, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bake4_clf as C
def load_parts(pre):
    X, M = [], []
    for pf in sorted(glob.glob(pre + ".part*.npz")):
        X.append(np.load(pf)["X"]); M += [json.loads(l) for l in open(pf.replace(".npz", ".jsonl"))]
    return np.concatenate(X), M
def score(X, M, jdir):
    out = {}
    for tag, fn in (("A", "clf_A.pkl"), ("B", "clf_B.pkl"), ("AB", "clf_AB.pkl")):
        m, fs = C.load_clf(f"{jdir}/{fn}"); P = C.proba(m, fs, X); cl = list(m.classes_)
        out[tag] = np.array([P[i, cl.index(r["sid"])] if r["sid"] in cl else np.nan for i, r in enumerate(M)])
        out[tag + "_top"] = np.array([cl[j] for j in P.argmax(1)])
    # w: raw peak of the w token in both recognisers (wx = xlsr = selection side, wt = timit = judge side)
    import huggingface_hub as h
    ix = json.load(open(h.hf_hub_download("facebook/wav2vec2-xlsr-53-espeak-cv-ft", "vocab.json")))["w"]; it = json.load(open(h.hf_hub_download("vitouphy/wav2vec2-xls-r-300m-timit-phoneme", "vocab.json")))["w"]
    for i, r in enumerate(M): r["wx"] = float(X[i, ix]); r["wt"] = float(X[i, 2 * 392 + it])
    for i, r in enumerate(M):
        r["PA"], r["PB"], r["PAB"] = [float(out[t][i]) for t in ("A", "B", "AB")]; r["top_AB"] = str(out["AB_top"][i]); r["top_A"] = str(out["A_top"][i]); r["top_B"] = str(out["B_top"][i])
    return M

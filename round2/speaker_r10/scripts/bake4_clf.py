"""Train/validate the held-out sound-ID classifier on HUMAN clips only (multinomial logistic regression on per-token max/mean posteriors of the two recognisers).
usage: bake4_clf.py cv  human_vec.npz   -> grouped (by speaker) 5-fold CV accuracy per sound, per feature set
       bake4_clf.py fit human_vec.npz OUT.pkl [featureset]
featuresets: xlsr (A), timit (B), both. Judge sound-ID prob P(sound | take) comes from predict_proba."""
from threadpoolctl import threadpool_limits; threadpool_limits(2)
import sys, json, pickle, numpy as np, collections
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
NX, NT = 392, 44
_keep = {}
def sel(X, fs):
    """X = log feats [xlsr max(392), xlsr mean, timit max(44), timit mean]. Uses MAX posteriors of tokens that exceed .2 in >=1% of the (human) training clips."""
    if "k" not in _keep:
        _keep["k"] = (np.where((np.exp(X[:, :NX]) > .2).mean(0) >= .01)[0], np.where((np.exp(X[:, 2 * NX:2 * NX + NT]) > .2).mean(0) >= .01)[0])
    kx, kt = _keep["k"]; n = len(kx)
    Z = np.hstack([X[:, kx], X[:, 2 * NX + kt]])
    return {"xlsr": Z[:, :n], "timit": Z[:, n:], "both": Z}[fs]
def prep(X): return np.log(np.clip(X, 1e-4, 1.0))
def mk(): return make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=300, class_weight="balanced"))
if __name__ == "__main__":
    mode, f = sys.argv[1], sys.argv[2]; X = np.load(f)["X"]; meta = json.load(open(f.replace(".npz", "_meta.json")))
    y = np.array([m["sid"] for m in meta]); g = np.array([m["spk"] if m["spk"] != "bar" else "bar" + m["file"] for m in meta]); X = prep(X)
    cnt = collections.Counter(y); keep = np.array([cnt[s] >= 8 for s in y])
    WEAK = ["digraph-ng", "digraph-zh", "cons-w", "digraph-th-quiet", "cons-s", "digraph-th-voiced", "stop-p", "stop-g"]
    if mode == "cv":
        for fs in ("xlsr", "timit", "both"):
            Z = sel(X, fs); pred = np.empty(len(y), object)
            for tr, te in GroupKFold(5).split(Z, y, g):
                tr = tr[keep[tr]]; m = mk().fit(Z[tr], y[tr]); pred[te] = m.predict(Z[te])
            ok = pred == y; per = {s: (int(ok[y == s].sum()), int((y == s).sum())) for s in sorted(cnt)}
            w = [s for s in WEAK if s in per and cnt[s] >= 8]; wo = sum(per[s][0] for s in w); wn = sum(per[s][1] for s in w)
            print(f"== {fs}: all {ok[keep].sum()}/{keep.sum()} = {ok[keep].mean():.2f} | weak(with data) {wo}/{wn} = {wo/wn:.2f}")
            print("  ", {s: f"{a}/{b}" for s, (a, b) in per.items() if s in WEAK})
            print("   lowest:", sorted(((a / b, s) for s, (a, b) in per.items() if b >= 8))[:6])
    else:
        fs = sys.argv[4] if len(sys.argv) > 4 else "both"; Z = sel(X, fs); m = mk().fit(Z[keep], y[keep]); pickle.dump((m, fs, _keep["k"]), open(sys.argv[3], "wb")); print("fit", fs, Z[keep].shape, list(m.classes_))

def load_clf(pkl):
    m, fs, k = pickle.load(open(pkl, "rb")); _keep["k"] = k; return m, fs
def proba(m, fs, X):
    """X raw (not log) feature matrix from vec()"""
    return m.predict_proba(sel(prep(X), fs))

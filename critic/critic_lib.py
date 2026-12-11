"""Shared code: manifests, model fit/predict, load/save. The critic is a REJECTOR and a progress meter. It never approves anything."""
import os, json
import numpy as np
from features import embed_items, gate_items, Embedder

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "cache")
EXCLUDE_STATUS_DEFAULT = {"known_wrong", "unreviewed", "rejected"}


def read_manifest(path):
    base = os.path.dirname(os.path.abspath(path))
    rows = []
    for line in open(path, encoding="utf-8"):
        if not line.strip():
            continue
        r = json.loads(line)
        if not os.path.isabs(r["path"]):
            r["path"] = os.path.normpath(os.path.join(base, r["path"]))
        r.setdefault("spk", "spk_unknown")
        r.setdefault("source", os.path.basename(path))
        rows.append(r)
    return rows


def items_from(path_or_dir, sid_names):
    """dir of wavs (sid = longest sound id that prefixes the file name, e.g. cons-f_ls1.5.wav) or a manifest .jsonl."""
    if os.path.isdir(path_or_dir):
        rows = []
        for f in sorted(os.listdir(path_or_dir)):
            if f.lower().endswith((".wav", ".mp3", ".flac")):
                stem = os.path.splitext(f)[0]
                c = [s for s in sid_names if stem == s or stem.startswith(s + "_") or stem.startswith(s + "-") and False]
                rows.append({"path": os.path.join(path_or_dir, f), "sid": max(c, key=len) if c else None, "spk": "spk_unknown", "source": os.path.basename(path_or_dir.rstrip("/"))})
        return rows
    return read_manifest(path_or_dir)


def make_X(E, G, layer, use_gates):
    X = E[:, layer, :]
    if use_gates:
        X = np.concatenate([X, G], axis=1)
    return X


def make_clf(kind):
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    if kind == "lr":
        from sklearn.linear_model import LogisticRegression
        return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=3000))
    from sklearn.neural_network import MLPClassifier
    return make_pipeline(StandardScaler(), MLPClassifier((256,), alpha=1e-2, max_iter=400, random_state=0))


def build_matrix(items, enc, augment_n, use_aug_for, embedder=None, seed=0):
    """Embeddings for every item (clean) and, for items where use_aug_for[i] is True, augmented copies.
    Returns E [N_rows, L+1, 2D], G [N_rows, 11], row_item [N_rows] (index into items), row_aug [N_rows]."""
    E, idx = embed_items(items, enc, CACHE, augment_n=augment_n, seed=seed, embedder=embedder, aug_mask=use_aug_for)
    G0 = gate_items(items, CACHE)
    keep = [k for k, (i, a) in enumerate(idx) if a == 0 or use_aug_for[i]]
    row_item = np.array([idx[k][0] for k in keep])
    row_aug = np.array([idx[k][1] for k in keep])
    return E[keep], G0[row_item], row_item, row_aug


def topk(proba, classes, sid, k):
    if sid not in classes:
        return None
    order = np.argsort(-proba)
    return bool(sid in [classes[j] for j in order[:k]])


def loso(items, E, G, row_item, row_aug, layer, use_gates, kind):
    """Leave-one-speaker-out. Train on every other speaker's rows (clean + augmented), test on the held-out speaker's CLEAN rows.
    Only test clips whose sound the training speakers also have are counted. Returns dict."""
    spk = np.array([it["spk"] for it in items])
    sid = np.array([it["sid"] for it in items])
    X = make_X(E, G, layer, use_gates)
    res, n_tot, hit1, hit3, details = {}, 0, 0, 0, []
    for s in sorted(set(spk)):
        tr = np.where(spk[row_item] != s)[0]
        te = np.where((spk[row_item] == s) & (row_aug == 0))[0]
        if len(set(spk[row_item][tr])) < 1 or len(tr) == 0:
            continue
        ytr = sid[row_item][tr]
        if len(set(ytr)) < 2:
            continue
        clf = make_clf(kind).fit(X[tr], ytr)
        cls = list(clf.classes_)
        te = [t for t in te if sid[row_item][t] in cls]
        if not te:
            continue
        P = clf.predict_proba(X[te])
        h1 = sum(topk(p, cls, sid[row_item][t], 1) for p, t in zip(P, te))
        h3 = sum(topk(p, cls, sid[row_item][t], 3) for p, t in zip(P, te))
        res[s] = {"n_test": len(te), "n_classes_train": len(cls), "top1": h1 / len(te), "top3": h3 / len(te),
                  "train_speakers": sorted(set(spk[row_item][tr]))}
        n_tot += len(te); hit1 += h1; hit3 += h3
    return {"per_speaker": res, "n_test": n_tot, "top1": hit1 / n_tot if n_tot else float("nan"), "top3": hit3 / n_tot if n_tot else float("nan")}


def save_model(out, clf, cfg, items, E, G, row_item, row_aug):
    import joblib
    os.makedirs(out, exist_ok=True)
    joblib.dump(clf, os.path.join(out, "clf.joblib"))
    clean = np.where(row_aug == 0)[0]
    Z = E[clean, cfg["layer"], :]
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
    np.savez(os.path.join(out, "ref_emb.npz"), emb=Z, sid=np.array([items[i]["sid"] for i in row_item[clean]]),
             spk=np.array([items[i]["spk"] for i in row_item[clean]]), path=np.array([items[i]["path"] for i in row_item[clean]]),
             source=np.array([items[i].get("source", "") for i in row_item[clean]]),
             mu=Z.mean(0))
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)


def load_model(path):
    import joblib
    cfg = json.load(open(os.path.join(path, "config.json")))
    clf = joblib.load(os.path.join(path, "clf.joblib"))
    ref = dict(np.load(os.path.join(path, "ref_emb.npz"), allow_pickle=False))
    return cfg, clf, ref

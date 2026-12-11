"""Score clips with a trained critic. REJECTOR / progress meter only, never approval.

  python critic/score.py --model critic/model/ --clips DIR_OR_MANIFEST [--out scores.jsonl] [--no-asr]

Per clip: top-1 sound, probability of the intended sound, rank of the intended sound (1 = best),
cosine distance to the nearest real clip of the intended sound (same encoder layer; the clip itself is ignored), and letter_name
(Whisper base.en via eval/gates.py: True = a letter name or a real word was heard, None = inconclusive / not applicable).
The intended sound comes from the manifest 'sid' or, for a folder, from the file name prefix (cons-f_ls1.5.wav -> cons-f).
"""
import argparse, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from critic_lib import *
from features import all_sids, embed_items, gate_items, Embedder


def score_items(model_dir, items, asr=True, embedder=None):
    cfg, clf, ref = load_model(model_dir) if isinstance(model_dir, str) else model_dir
    classes = list(clf.classes_)
    if embedder is None:
        embedder = Embedder(cfg["encoder"])
    E, idx = embed_items(items, cfg["encoder"], CACHE, 0, embedder=embedder)
    G = gate_items(items, CACHE) if cfg["gates"] else None
    X = make_X(E, G, cfg["layer"], cfg["gates"])
    P = clf.predict_proba(X)
    Z = E[:, cfg["layer"], :]
    Z = Z / (np.linalg.norm(Z, axis=1, keepdims=True) + 1e-9)
    if asr:
        import gates
    out = []
    for i, it in enumerate(items):
        sid, p = it.get("sid"), P[i]
        order = np.argsort(-p)
        r = {"path": it["path"], "sid": sid, "source": it.get("source"), "spk": it.get("spk"), "top1": classes[order[0]], "p_top1": float(p[order[0]]),
             "top3": [classes[j] for j in order[:3]], "p_intended": None, "rank_intended": None, "cos_dist_nearest_real": None,
             "intended_in_model": sid in classes}
        if sid in classes:
            j = classes.index(sid)
            r["p_intended"] = float(p[j])
            r["rank_intended"] = int(1 + (p > p[j]).sum())
            m = (ref["sid"] == sid) & (ref["path"] != os.path.abspath(it["path"])) & (ref["path"] != it["path"])
            if m.any():
                r["cos_dist_nearest_real"] = float(1 - (ref["emb"][m] @ Z[i]).max())
        if asr and sid:
            g = gates.asr_letter_name(it["path"], sid)
            r["letter_name"] = None if g["passed"] is None else (not g["passed"])
            r["heard"] = g["value"]
        else:
            r["letter_name"], r["heard"] = None, None
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--clips", required=True, help="folder of wavs named <sid>_*.wav, or a manifest .jsonl")
    ap.add_argument("--out")
    ap.add_argument("--no-asr", action="store_true")
    a = ap.parse_args()
    items = items_from(a.clips, all_sids())
    res = score_items(a.model, items, asr=not a.no_asr)
    for r in res:
        print(f"{os.path.basename(r['path']):34s} intended={r['sid']} top1={r['top1']} p={r['p_intended']} rank={r['rank_intended']} cosd={r['cos_dist_nearest_real']} letter_name={r['letter_name']}")
    if a.out:
        with open(a.out, "w") as f:
            for r in res:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()

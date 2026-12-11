"""Train the sound-ID critic (47 sounds) from one or more manifests.

  python critic/train_critic.py --manifests refdata/manifest.jsonl [harvest/manifest.jsonl ...] --out critic/model/

Manifest rows need: path (absolute or relative to the manifest), sid; spk strongly recommended (it drives the speaker-held-out splits).
Rows whose status is known_wrong / unreviewed / rejected are skipped unless --status is given. Never use this as approval.
Model choice (encoder x layer x gate-features x classifier) is made by leave-one-speaker-out validation; see cv.json in --out.
"""
import argparse, json, os, sys, itertools, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from critic_lib import *
from features import Embedder, GATE_NAMES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifests", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--status", nargs="*", help="whitelist of status values (default: everything except known_wrong/unreviewed/rejected)")
    ap.add_argument("--exclude-source", nargs="*", default=[], help="drop rows from these sources")
    ap.add_argument("--exclude-spk", nargs="*", default=[], help="drop these speakers (to hold them out of a model)")
    ap.add_argument("--encoders", nargs="+", default=["wavlm", "wav2vec2"])
    ap.add_argument("--layers", nargs="+", type=int, default=[4, 6, 8, 10])
    ap.add_argument("--clfs", nargs="+", default=["lr", "mlp"])
    ap.add_argument("--augment", type=int, default=6, help="augmented copies per clip in TRAINING (pitch/speed/noise); 0 to turn off")
    ap.add_argument("--aug-max-per-sid", type=int, default=12, help="only augment clips of sounds that have fewer clean clips than this per speaker pool (keeps big sets cheap)")
    ap.add_argument("--fixed", help="skip selection: enc:layer:gates:clf, e.g. wavlm:8:0:lr")
    a = ap.parse_args()

    items = []
    for m in a.manifests:
        items += read_manifest(m)
    ok = (set(a.status) if a.status else None)
    items = [r for r in items if (r.get("status") in ok if ok else r.get("status") not in EXCLUDE_STATUS_DEFAULT)
             and r.get("source") not in a.exclude_source and r.get("spk") not in a.exclude_spk and r.get("sid")]
    spk = sorted({r["spk"] for r in items})
    print(f"{len(items)} clips, {len({r['sid'] for r in items})} sounds, speakers: {spk}")
    if len(spk) < 2:
        print("WARNING: fewer than 2 speakers: no speaker-held-out validation is possible; the model is trained blind to its own accuracy.")
    # augment only sounds that are rare per pool (tiny sets); with harvested data of hundreds of clips per sound it is skipped
    from collections import Counter
    cnt = Counter(r["sid"] for r in items)
    use_aug = [cnt[r["sid"]] < a.aug_max_per_sid for r in items]
    n_aug = a.augment

    cfgs = [(e, l, g, c) for e in a.encoders for l in a.layers for g in (0, 1) for c in a.clfs]
    if a.fixed:
        e, l, g, c = a.fixed.split(":")
        cfgs = [(e, int(l), int(g), c)]
    cv, mats = [], {}
    for enc in sorted({c[0] for c in cfgs}):
        t0 = time.time()
        emb = Embedder(enc)
        mats[enc] = build_matrix(items, enc, n_aug, use_aug, embedder=emb)
        print(f"embedded with {enc}: {mats[enc][0].shape} in {time.time()-t0:.0f}s")
        del emb
    if len(spk) >= 2:
        for (enc, l, g, c) in cfgs:
            E, G, ri, ra = mats[enc]
            r = loso(items, E, G, ri, ra, l, g, c)
            cv.append({"encoder": enc, "layer": l, "gates": g, "clf": c, "top1": r["top1"], "top3": r["top3"], "n_test": r["n_test"], "per_speaker": r["per_speaker"]})
            print(f"  {enc:8s} L{l:<2d} gates={g} {c:3s}  LOSO top1={r['top1']:.3f} top3={r['top3']:.3f} n={r['n_test']}")
        best = max(cv, key=lambda x: (x["top1"], x["top3"])) if not a.fixed else cv[0]
        sel = (best["encoder"], best["layer"], best["gates"], best["clf"])
    else:
        sel = cfgs[0]
    enc, l, g, c = sel
    E, G, ri, ra = mats[enc]
    X = make_X(E, G, l, g)
    y = np.array([items[i]["sid"] for i in ri])
    clf = make_clf(c).fit(X, y)
    cfg = {"encoder": enc, "layer": l, "gates": g, "clf": c, "classes": [str(x) for x in clf.classes_], "gate_names": GATE_NAMES,
           "n_clips": len(items), "n_train_rows": int(len(y)), "speakers": spk, "sources": sorted({r.get("source", "") for r in items}),
           "augment": n_aug, "note": "REJECTOR / progress meter only. Never approval. Selection by leave-one-speaker-out."}
    save_model(a.out, clf, cfg, items, E, G, ri, ra)
    json.dump({"selected": {"encoder": enc, "layer": l, "gates": g, "clf": c}, "grid": cv}, open(os.path.join(a.out, "cv.json"), "w"), indent=1)
    print("selected", sel, "-> saved", a.out)


if __name__ == "__main__":
    main()

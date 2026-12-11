"""Round 2 listener: (1) build augmented waveforms in parallel, (2) embed every clip (+augmented copies) with each frozen encoder.
   python make_tables.py aug      # CPU, writes aug/<id>.npy lists
   python make_tables.py embed ENC   # GPU, writes emb_<ENC>.npy + index
Item list = manifest rows + negatives (not near-miss: those reuse the real clip's embedding).
Augmented copies: train items get K_ALL copies; real train items get K_REAL copies (the 'real only + more augmentation' control needs more)."""
import os, sys, json, hashlib
sys.dont_write_bytecode = True
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import feats
R2 = os.path.abspath(os.path.join(HERE, ".."))
D = os.path.join(R2, "data")
K_ALL, K_REAL = 4, 16
EXTRA = os.environ.get("EXTRA_MANIFEST")  # optional: second builder's voices manifest (same schema, with split marks); see lib.load_meta
AUG = os.path.join(HERE, "aug")

def items():
    sp = json.load(open(os.path.join(HERE, "splits.json")))["items"]
    out = []
    for l in open(os.path.join(D, "manifest.jsonl")):
        r = json.loads(l); out.append((r["id"], os.path.join(D, r["path"]), r["kind"], sp[r["id"]]["role"]))
    for l in open(os.path.join(D, "negatives.jsonl")):
        r = json.loads(l)
        if r["neg_type"] != "near_miss":
            out.append((r["id"], os.path.join(D, r["path"]), "neg", sp[r["id"]]["role"]))
    if EXTRA:
        import lib
        for i, v in lib.load_meta()[0].items():
            if "_path" in v: out.append((i, v["_path"], "converted", v["role"]))
    return out

def n_aug(kind, role):
    if role in ("T1", "T2", "T2conv", "T3", "excl_T1src", "excl"):
        return 0
    return K_REAL if kind == "real" else K_ALL

def key(i):
    return hashlib.md5(i.encode()).hexdigest()[:16]

def _job(a):
    i, path, na = a
    y = feats.load16(path)
    outs = []
    for k in range(1, na + 1):
        rng = np.random.default_rng(int(hashlib.md5(f"{i}|{k}".encode()).hexdigest()[:8], 16))
        outs.append(feats.augment(y, rng).astype(np.float16))
    np.save(os.path.join(AUG, key(i) + ".npy"), np.array(outs, dtype=object), allow_pickle=True)
    return i

if __name__ == "__main__":
    mode = sys.argv[1]
    it = items()
    os.makedirs(AUG, exist_ok=True)
    if mode == "aug":
        from multiprocessing import Pool
        jobs = [(i, p, n_aug(k, r)) for i, p, k, r in it if n_aug(k, r) > 0 and not os.path.exists(os.path.join(AUG, key(i) + ".npy"))]
        print(len(jobs), "clips to augment", flush=True)
        with Pool(12) as pool:
            for n, _ in enumerate(pool.imap_unordered(_job, jobs, chunksize=4)):
                if n % 200 == 0: print(n, flush=True)
    elif mode == "embed":
        enc = sys.argv[2]
        emb = feats.Embedder(enc)
        rows, meta = [], []
        for n, (i, p, k, r) in enumerate(it):
            y = feats.load16(p)
            rows.append(emb(y)); meta.append((i, 0))
            na = n_aug(k, r)
            if na:
                ag = np.load(os.path.join(AUG, key(i) + ".npy"), allow_pickle=True)
                for a, w in enumerate(ag, 1):
                    rows.append(emb(w.astype(np.float32))); meta.append((i, a))
            if n % 100 == 0: print(n, len(rows), flush=True)
        np.save(os.path.join(HERE, f"emb_{enc}.npy"), np.stack(rows))
        json.dump(meta, open(os.path.join(HERE, f"emb_{enc}_index.json"), "w"))
        print("done", np.stack(rows).shape)

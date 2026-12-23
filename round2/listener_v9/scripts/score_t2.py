"""Score T2 / CAL / the pairs7 calibration rows with one model, with test-time-augmentation (TTA) variants of the input.   (2026-12-19)
  python -I score_t2.py NAME onnx FILE.onnx SET [SET ...]   |   python -I score_t2.py NAME big ../listener_v6/export/listener_v6.pt SET ...     (big = teacher; GPU, orig variant only)
SET in t2 | cal | p7  (p7 = the pairs7 val + nnval rows, the validation side of the shipped M3 calibration).
Writes listener_v9/t2/preds/NAME__SET.npz: pc [n, V] verifier p(correct | asked sound) for each variant, pa [n, V] classifier p(asked), top1 [n].
Variants (all on the prepared clip, before the log-mel): 0 = exactly listener_v4_features.prepare; 1 = clip window shifted +40 ms; 2 = shifted -40 ms; 3 = first 25 ms cropped; 4 = last 25 ms cropped.
The app cost of TTA with V variants = V x one ONNX run (feature step is cheap): time per run is printed."""
import os, sys, pickle, time, numpy as np
sys.dont_write_bytecode = True
R = os.path.expanduser("~/kamal/phonics-model/round2"); V9 = R + "/listener_v9"; V7 = R + "/listener_v7"; sys.path.insert(0, V7 + "/export")
name, kind, path = sys.argv[1:4]; sets = sys.argv[4:]; os.makedirs(V9 + "/t2/preds", exist_ok=True)
def load(sname):
    if sname == "t2": return pickle.load(open(V9 + "/t2/t2_rows.pkl", "rb"))
    if sname == "cal": return pickle.load(open(V9 + "/t2/cal_rows.pkl", "rb"))
    if sname == "cdev": return pickle.load(open(V9 + "/clean/cdev_rows.pkl", "rb"))
    if sname == "cdevv2": return pickle.load(open(V9 + "/clean/cdev_rows_v2.pkl", "rb"))   # 12-22: the dev pool cls2's thresholds were fitted on (without the 313 cut-outs), kept for a same-thresholds comparison   # 12-21 clean dev pool (allow-listed VCTK dev speakers only; build_cdev.py)
    if sname == "p7": return [r for r in pickle.load(open(V7 + "/work/pairs7.pkl", "rb")) if r["set"] in ("val", "nnval")]
if kind == "onnx":
    import onnxruntime as ort
    from listener_v4_features import trim, window, logmel, prepare
    NV = 5
    def variant(y, v):
        y = trim(y)
        if len(y) < 4800: y = np.pad(y, (0, 4800 - len(y)))
        if v == 3 and len(y) > 4800 + 400: y = y[400:]
        if v == 4 and len(y) > 4800 + 400: y = y[:-400]
        w = window(y)
        if v == 1: w = np.concatenate([np.zeros(640, np.float32), w[:-640]])
        if v == 2: w = np.concatenate([w[640:], np.zeros(640, np.float32)])
        return logmel(w)
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; sess = ort.InferenceSession(path, so)
    chk = np.random.default_rng(0).standard_normal(8000).astype(np.float32) * 0.1
    assert np.allclose(variant(chk, 0), prepare(chk), atol=1e-5)
    for sname in sets:
        rows = load(sname); n = len(rows); pc = np.zeros((n, NV), np.float32); pa = np.zeros((n, NV), np.float32); top1 = np.zeros(n, np.int64); cache = {}; t0 = time.time(); nrun = 0; trun = 0.0
        for i, r in enumerate(rows):
            k = id(r["wave"])
            if k not in cache:
                if len(cache) > 400: cache.clear()
                cache[k] = [variant(r["wave"], v)[None, None] for v in range(NV)]
            for v in range(NV):
                t1 = time.time(); lp, p = sess.run(None, {"logmel": cache[k][v], "sid": np.array([r["ask"]], np.int64)}); trun += time.time() - t1; nrun += 1
                q = np.exp(lp[0]); pc[i, v] = p[0]; pa[i, v] = q[r["ask"]]
                if v == 0: top1[i] = int(q[:47].argmax())
        np.savez(V9 + f"/t2/preds/{name}__{sname}.npz", pc=pc, pa=pa, top1=top1); print("saved", name, sname, n, round(time.time() - t0), "s;", round(1000 * trun / nrun, 1), "ms per ONNX run (1 thread, loaded box)", flush=True)
else:
    import torch; sys.path.insert(0, R + "/listener_v6/export"); from scorer import load_scorer
    sc = load_scorer(path, None, "cuda")
    for sname in sets:
        rows = load(sname); n = len(rows); pc = np.zeros((n, 1), np.float32); pa = np.zeros((n, 1), np.float32); top1 = np.zeros(n, np.int64); cache = {}; t0 = time.time()
        with torch.no_grad():
            for i, r in enumerate(rows):
                k = id(r["wave"])
                if k not in cache:
                    if len(cache) > 400: cache.clear()
                    w = torch.tensor(r["wave"])[None].cuda(); f = sc.features(w); lg = sc.head(f); cache[k] = (f, lg, torch.softmax(lg, -1)[0].cpu().numpy())
                f, lg, q = cache[k]; kk = torch.tensor([r["ask"]]).cuda()
                pc[i, 0] = float(torch.stack([torch.sigmoid(v(f, lg, kk, sc.mu, sc.sd)) for v in sc.vms]).mean()); pa[i, 0] = q[r["ask"]]; top1[i] = int(q[:47].argmax())
        np.savez(V9 + f"/t2/preds/{name}__{sname}.npz", pc=pc, pa=pa, top1=top1); print("saved", name, sname, n, round(time.time() - t0), "s", flush=True)

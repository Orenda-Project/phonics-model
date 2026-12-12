"""score every row of work/pairs7.pkl with one model -> preds/pairs_NAME.npz (pc = verifier p(correct | asked sound), pa = classifier p(asked), top1, nc = p('not a clean sound')).
   python -I score_pairs7.py NAME onnx FILE.onnx   |   python -I score_pairs7.py NAME big export/listener_v6.pt"""
import os, sys, pickle, numpy as np, time
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); V7 = os.path.dirname(HERE); sys.path.insert(0, HERE)
name, kind, path = sys.argv[1:4]; rows = pickle.load(open(os.path.join(V7, "work", "pairs7.pkl"), "rb")); n = len(rows)
pc = np.zeros(n, np.float32); pa = np.zeros(n, np.float32); top1 = np.zeros(n, np.int64); nc = np.zeros(n, np.float32); t0 = time.time()
if kind == "onnx":
    import onnxruntime as ort; sys.path.insert(0, os.path.join(V7, "export")); from listener_v4_features import prepare
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; s = ort.InferenceSession(path, so)
    for i, r in enumerate(rows):
        lp, p = s.run(None, {"logmel": prepare(r["wave"])[None, None], "sid": np.array([r["ask"]], np.int64)}); q = np.exp(lp[0]); pc[i] = p[0]; pa[i] = q[r["ask"]]; top1[i] = int(q[:47].argmax()); nc[i] = q[47]
else:
    import torch; sys.path.insert(0, os.path.join(os.path.dirname(V7), "listener_v6", "export")); from scorer import load_scorer
    sc = load_scorer(path, None, "cuda")
    with torch.no_grad():
        for i, r in enumerate(rows):
            w = torch.tensor(r["wave"])[None].cuda(); f = sc.features(w); lg = sc.head(f); k = torch.tensor([r["ask"]]).cuda(); q = torch.softmax(lg, -1)[0].cpu().numpy()
            pc[i] = float(torch.stack([torch.sigmoid(v(f, lg, k, sc.mu, sc.sd)) for v in sc.vms]).mean()); pa[i] = q[r["ask"]]; top1[i] = int(q[:47].argmax()); nc[i] = q[47]
np.savez(os.path.join(V7, "preds", f"pairs_{name}.npz"), pc=pc, pa=pa, top1=top1, nc=nc); print("saved", name, n, round(time.time() - t0), "s")

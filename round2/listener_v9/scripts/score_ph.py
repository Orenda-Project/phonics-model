"""Score the phone-ised rows (t2_ph, cal_ph; see build_ph.py) with X1 (variant 0, like score_t2) and/or a detector.   python -I score_ph.py X1 SET...   |   python -I score_ph.py av NAME SET...
Writes listener_v9/t2/preds/X1__SET.npz (pc [n,1]) or AV_NAME__SET.npz (pv [n])."""
import os, sys, pickle, numpy as np
R = os.path.expanduser("~/kamal/phonics-model/round2"); V9 = R + "/listener_v9"; sys.path.insert(0, R + "/listener_v7/export")
from listener_v4_features import prepare
import onnxruntime as ort
so = ort.SessionOptions(); so.intra_op_num_threads = 1
if sys.argv[1] == "X1": path = R + "/listener_v7/work/expX1/listener_v7_tiny_3mb.onnx"; sets = sys.argv[2:]; out = lambda s: f"{V9}/t2/preds/X1__{s}.npz"
else: name = sys.argv[2]; path = f"{V9}/av/{name}/av.onnx"; sets = sys.argv[3:]; out = lambda s: f"{V9}/t2/preds/AV_{name}__{s}.npz"
sess = ort.InferenceSession(path, so)
for s in sets:
    rows = pickle.load(open(f"{V9}/t2/{s}_rows.pkl", "rb")); v = np.zeros(len(rows), np.float32)
    for i, r in enumerate(rows):
        x = prepare(r["wave"])[None, None]; o = sess.run(None, {"logmel": x, "sid": np.array([r["ask"]], np.int64)}); v[i] = o[1][0] if sys.argv[1] == "X1" else o[0][0]
    np.savez(out(s), pc=v[:, None]) if sys.argv[1] == "X1" else np.savez(out(s), pv=v); print("saved", s, len(rows), flush=True)

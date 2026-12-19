"""Score T2 / CAL / p7 with the added-vowel detector.   python -I score_av.py NAME SET [SET ...]   (SET in t2 | cal | p7)
Detector input = listener_v4_features.prepare(wave) (the same log-mel the listener gets) + the asked sound id. Writes listener_v9/t2/preds/AV_NAME__SET.npz  pv [n] = p(vowel after the sound).  Prints ONNX ms per call (1 thread, loaded box)."""
import os, sys, pickle, time, numpy as np
sys.dont_write_bytecode = True
R = os.path.expanduser("~/kamal/phonics-model/round2"); V9 = R + "/listener_v9"; V7 = R + "/listener_v7"; sys.path.insert(0, V7 + "/export")
from listener_v4_features import prepare
import onnxruntime as ort
name, sets = sys.argv[1], sys.argv[2:]
def load(s):
    if s == "t2": return pickle.load(open(V9 + "/t2/t2_rows.pkl", "rb"))
    if s == "cal": return pickle.load(open(V9 + "/t2/cal_rows.pkl", "rb"))
    return [r for r in pickle.load(open(V7 + "/work/pairs7.pkl", "rb")) if r["set"] in ("val", "nnval")]
so = ort.SessionOptions(); so.intra_op_num_threads = 1; sess = ort.InferenceSession(f"{V9}/av/{name}/av.onnx", so)
for s in sets:
    rows = load(s); pv = np.zeros(len(rows), np.float32); cache = {}; tr = 0.0
    for i, r in enumerate(rows):
        k = id(r["wave"])
        if k not in cache:
            if len(cache) > 400: cache.clear()
            cache[k] = prepare(r["wave"])[None, None]
        t = time.time(); pv[i] = sess.run(None, {"logmel": cache[k], "sid": np.array([r["ask"]], np.int64)})[0][0]; tr += time.time() - t
    np.savez(f"{V9}/t2/preds/AV_{name}__{s}.npz", pv=pv); print("saved", name, s, len(rows), round(1000 * tr / len(rows), 2), "ms/run", flush=True)

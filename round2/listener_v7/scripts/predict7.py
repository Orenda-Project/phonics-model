"""score the v6 eval pack (+ held-out speechocean child phones) with one model. big: Listener checkpoint; onnx: tiny student (logmel [1,1,64,98] (+ sid) -> logprobs [,pcorrect])
   python predict6.py NAME big CKPT ENC | python predict6.py NAME onnx FILE.onnx"""
import os, sys, pickle, numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib6 import *
V7=os.path.join(os.path.dirname(V6),"listener_v7")
name, kind, path = sys.argv[1:4]; items = pickle.load(open(os.path.join(V6, "evalpack6.pkl"), "rb")); os.makedirs(os.path.join(V7, "preds"), exist_ok=True)
import evalsets
from data import Pack, fit_window
def phones():
    packs = [Pack(os.path.join(R2, "listener_v4", "work", n)) for n in ("so762", "cp")]
    return evalsets.phone_eval_set(packs, "test", "iso", 6000, 4, groups=["child"])
out = {}
if kind == "big":
    import torch; sys.path.insert(0, V4S); from model import Listener
    m = Listener(sys.argv[4], pretrained=False, mask_p=0.0).cuda(); m.load_state_dict(torch.load(path, map_location="cpu")); m.eval()
    out["probs"] = evalsets.predict(m, [i["wave"] for i in items]); ph = phones(); out["ph_probs"] = evalsets.predict(m, ph[0]); out["ph_y"] = ph[1]
else:
    import onnxruntime as ort; sys.path.insert(0, os.path.join(V7, "export")); from listener_v4_features import prepare
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; sess = ort.InferenceSession(path, so); ins = [i.name for i in sess.get_inputs()]; has_sid = "sid" in ins
    def run(w, sids=None):
        x = prepare(w)[None, None]
        if not has_sid: return np.exp(sess.run(None, {"logmel": x})[0][0]), None
        pcs = []
        for s in (sids or [0]):
            lp, pc = sess.run(None, {"logmel": x, "sid": np.array([s], np.int64)}); pcs.append(float(pc[0]))
        return np.exp(lp[0]), max(pcs)
    P, PC = [], []
    for i in items: p, pc = run(i["wave"], i["accept"]); P.append(p); PC.append(pc if pc is not None else np.nan)
    out["probs"] = np.array(P); out["pc"] = np.array(PC); ph = phones(); out["ph_probs"] = np.array([run(w)[0] for w in ph[0]]); out["ph_y"] = ph[1]
np.savez(os.path.join(V7, "preds", name + ".npz"), **out); print("saved", name, out["probs"].shape)

"""write export/thresholds.json, sids.json, example.py from the metrics files (thresholds come from validation data only)."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib6 import V6, SIDS
E = os.path.join(V6, "export"); P = os.path.join(V6, "preds"); T = {}
for key, f in (("big_verifier", "ver_c5_chk.pc"), ("big_classifier", "c5_chk.p"), ("tiny_1mb_verifier", "v6_tiny_1mb.pc"), ("tiny_3mb_verifier", "v6_tiny_3mb.pc")):
    T[key] = json.load(open(os.path.join(P, f + ".metrics.json")))["thr"]
json.dump(T, open(os.path.join(E, "thresholds.json"), "w"), indent=1); json.dump(SIDS, open(os.path.join(E, "sids.json"), "w"))
open(os.path.join(E, "example.py"), "w").write('''# Score one clip with the v6 tiny listener (onnxruntime + numpy + soundfile). The clip must be mono 16 kHz.
import json, numpy as np, soundfile as sf, onnxruntime as ort
from listener_v4_features import prepare              # plain numpy, copy it into the app
sids = json.load(open("sids.json")); thr = json.load(open("thresholds.json"))["tiny_3mb_verifier"]   # thr["0.1"]: 10% of wrong clips get through on validation data
sess = ort.InferenceSession("listener_v6_tiny_3mb.onnx"); y, sr = sf.read("clip.wav", dtype="float32"); assert sr == 16000 and y.ndim == 1
want = "cons-m"; x = prepare(y)[None, None]
lp, pc = sess.run(None, {"logmel": x, "sid": np.array([sids.index(want)], np.int64)})   # lp: 48 log-probs (47 sounds + 'not a clean sound'); pc: p(correct) for the asked sound
p = np.exp(lp[0]); top3 = [sids[i] for i in np.argsort(-p[:47])[:3]]
print("top3", top3, "p(correct) %.2f" % pc[0], "-> correct" if pc[0] > thr["0.1"] else "-> not sure")   # NOT safe to tell a child 'wrong': see RESULTS.md
''')
print(json.dumps(T)[:600])

# Score one clip with the tiny listener (onnxruntime + numpy + soundfile). The clip must be mono 16 kHz.
import json, numpy as np, soundfile as sf, onnxruntime as ort
from listener_v4_features import prepare              # plain numpy, copy it into the app
sids = json.load(open("sids.json")); thr = json.load(open("tiny_thresholds.json"))   # thr["0.10"] = accept p(intended) above this (10% of wrong clips get through)
sess = ort.InferenceSession("listener_v4_tiny.onnx"); y, sr = sf.read("clip.wav", dtype="float32"); assert sr == 16000 and y.ndim == 1
p = np.exp(sess.run(None, {"logmel": prepare(y)[None, None]})[0][0])    # 48 probabilities: 47 sounds + 'not a clean sound'
want = "cons-m"; top3 = [sids[i] for i in np.argsort(-p[:47])[:3]]
print("top3", top3, "p(want) %.2f" % p[sids.index(want)], "-> correct" if p[sids.index(want)] > thr["0.10"] else "-> not sure")

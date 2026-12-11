# Tiny listener usage (16 kHz mono, up to 2 s). pip install onnxruntime soundfile librosa numpy
import numpy as np, onnxruntime as ort, librosa, json
SIDS = json.load(open("sids.json"))                       # 47 sound ids; class 47 = "not a clean sound"
sess = ort.InferenceSession("tiny_distill.onnx", providers=["CPUExecutionProvider"])
y, _ = librosa.load("clip.wav", sr=16000, mono=True)       # any gain; trim leading/trailing silence if you can
y = y[: 2 * 16000].astype(np.float32)[None]
p = np.exp(sess.run(None, {"wave": y})[0][0])
intended = SIDS.index("cons-f")                           # the sound the child was asked for
t_ok, t_wrong = 0.05, 0.02                                # take t from onnx_distill.json (thresholds_honest) and t_low
print("top3:", [(SIDS[i], round(float(p[i]), 3)) for i in np.argsort(-p[:47])[:3]])
print("verdict:", "correct" if p[intended] > t_ok else "wrong" if p[intended] < t_wrong else "not sure")

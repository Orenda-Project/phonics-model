"""write export/thresholds.json (+ sids.json, scorer.py, example.py) from preds/calib_*.json. python -I make_export7.py KEY=CALIB_NAME ...   e.g. 3mb=B_3mb 1mb=B_1mb 5mb=B_5mb big=c5_big"""
import os, sys, json, shutil
HERE = os.path.dirname(os.path.abspath(__file__)); V7 = os.path.dirname(HERE); E = os.path.join(V7, "export"); T = {}
for kv in sys.argv[1:]:
    k, n = kv.split("="); c = json.load(open(os.path.join(V7, "preds", f"calib_{n}.json"))); T[("big" if k == "big" else f"tiny_{k}")] = c["shipped_thresholds"]; T[("big" if k == "big" else f"tiny_{k}")]["source_scores"] = f"preds/pairs_{n}.npz"
json.dump(T, open(os.path.join(E, "thresholds.json"), "w"), indent=1)
shutil.copy(os.path.join(HERE, "scorer_tiny_template.py"), os.path.join(E, "scorer.py"))
open(os.path.join(E, "example.py"), "w").write('''# Score one clip with the v7 tiny listener (onnxruntime + numpy + soundfile). The clip must be mono 16 kHz. Files needed beside this script:
# scorer.py, listener_v4_features.py, sids.json, thresholds.json, listener_v7_tiny_3mb.onnx
import soundfile as sf
from scorer import TinyListener
y, sr = sf.read("clip.wav", dtype="float32"); assert sr == 16000 and y.ndim == 1
L = TinyListener("listener_v7_tiny_3mb.onnx", size_key="3mb", target="0.1")     # target "0.1" = about 10% of wrong clips get through on validation data; "0.05" = stricter
r = L.judge(y, "cons-m")        # the sound the child was asked for (id from sids.json)
print(r)                        # verdict: correct | not_sure | wrong  (never tell a child "wrong" on this alone: see RESULTS.md)
''')
print("written", list(T))

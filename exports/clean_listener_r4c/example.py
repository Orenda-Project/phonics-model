# Score one clip with the v7 tiny listener (onnxruntime + numpy + soundfile). The clip must be mono 16 kHz. Files needed beside this script:
# scorer.py, listener_v4_features.py, sids.json, thresholds.json, listener_v7_tiny_3mb.onnx
import soundfile as sf
from scorer import TinyListener
y, sr = sf.read("clip.wav", dtype="float32"); assert sr == 16000 and y.ndim == 1
L = TinyListener("listener_v7_tiny_3mb.onnx", size_key="3mb", target="0.1")     # target "0.1" = about 10% of wrong clips get through on validation data; "0.05" = stricter
r = L.judge(y, "cons-m")        # the sound the child was asked for (id from sids.json)
print(r)                        # verdict: correct | not_sure | wrong  (never tell a child "wrong" on this alone: see RESULTS.md)

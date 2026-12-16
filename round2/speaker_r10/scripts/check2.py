"""Second, independent checker: tiny v7 listener (5 MB) from round2/listener_v7/export. usage (.venv-a): check2.py CLIPDIR -> verdict per sound + counts. Clips are resampled to 16 kHz."""
import sys, os, json, glob, numpy as np, soundfile as sf, librosa
A = os.path.abspath(sys.argv[1]); E7 = os.path.expanduser("~/kamal/phonics-model/round2/listener_v7/export"); sys.path.insert(0, E7); os.chdir(E7)
from scorer import TinyListener
L = TinyListener("listener_v7_tiny_5mb.onnx", size_key="5mb", target="0.1"); res = {}
for p in sorted(glob.glob(A + "/*.wav")):
    sid = os.path.basename(p)[:-4]; y, sr = sf.read(p, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    y = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y
    try: r = L.judge(y, sid); res[sid] = r
    except Exception as e: res[sid] = {"verdict": "error", "err": repr(e)[:60]}
vs = [r.get("verdict") if isinstance(r, dict) else str(r) for r in res.values()]
print("tiny v7 5mb verdicts:", {v: vs.count(v) for v in set(vs)}); json.dump(res, open(A + "/check2.json", "w"), indent=1, default=str)

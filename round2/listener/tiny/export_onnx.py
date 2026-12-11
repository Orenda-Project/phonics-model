"""Export tiny_<tag>.pt to ONNX (input: waveform [1, T] float32 16 kHz; output: log-probs [1, 48]); measure size, CPU speed, parity.
   python export_onnx.py TAG"""
import os, sys, time, json
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "pylib"))
import numpy as np, torch
from tiny_model import Tiny
tag = sys.argv[1]
d = torch.load(os.path.join(HERE, f"tiny_{tag}.pt"), map_location="cpu")
m = Tiny(); m.load_state_dict(d["state"]); m.eval()
y0 = torch.randn(1, 32000) * 0.1
ref0 = m(y0).detach(); m.onnx = True; print("mel_conv parity vs torchaudio:", float((m(y0).detach() - ref0).abs().max()))
x = torch.randn(1, 24000)
out = os.path.join(HERE, f"tiny_{tag}.onnx")
try:
    torch.onnx.export(m, (x,), out, input_names=["wave"], output_names=["logprobs"], dynamic_axes={"wave": {1: "T"}}, opset_version=17, dynamo=False)
    mode = "waveform"
except Exception as ex:
    print("waveform export failed:", repr(ex)[:300]); raise
import onnxruntime as ort
so = ort.SessionOptions(); so.intra_op_num_threads = 1
s = ort.InferenceSession(out, so, providers=["CPUExecutionProvider"])
y = torch.randn(1, 16000 * 2) * 0.1
ref = m(y).detach().numpy(); got = s.run(None, {"wave": y.numpy()})[0]
t = []
for _ in range(30):
    t0 = time.time(); s.run(None, {"wave": y.numpy()}); t.append(time.time() - t0)
r = {"onnx_bytes": os.path.getsize(out), "params": sum(p.numel() for p in m.parameters()), "parity_max_abs": float(np.abs(ref - got).max()), "cpu_ms_2s_clip_1thread_median": 1000 * float(np.median(t)),
     "thresholds_honest": {str(k): v for k, v in d["t_honest"].items()}, "t_low": d["t_low"], "mode": mode}
json.dump(r, open(os.path.join(HERE, f"onnx_{tag}.json"), "w"), indent=1); print(r)

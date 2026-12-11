"""export TinyNet to ONNX (opset 13, dynamic time axis), check parity with onnxruntime, time it on one CPU thread, write features.py / example.py next to it.
   python export_tiny.py runs/tiny1/tiny.pt export/"""
import os, sys, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tiny import *
ck, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
sd = torch.load(ck, map_location="cpu"); net = TinyNet(); net.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("net.")}); net.eval()
class WithSoftmax(torch.nn.Module):
    def __init__(s, n): super().__init__(); s.n = n
    def forward(s, x): return torch.log_softmax(s.n(x), -1)
x = torch.randn(1, 1, NMEL, 98)
path = os.path.join(out, "listener_v4_tiny.onnx")
torch.onnx.export(WithSoftmax(net), x, path, input_names=["logmel"], output_names=["logprobs"], dynamic_axes={"logmel": {3: "T"}}, opset_version=13, dynamo=False)
import onnxruntime as ort, onnx
m = onnx.load(path); onnx.checker.check_model(m); ops = sorted({n.op_type for n in m.graph.node}); print("ops", ops, "size MB", os.path.getsize(path) / 1e6)
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1; s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
w = np.random.randn(16000).astype(np.float32); f = logmel_np(fit_window_np(w))[None, None]
net.eval(); a = s.run(None, {"logmel": f})[0]; b = WithSoftmax(net)(torch.from_numpy(f)).detach().numpy(); print("parity max abs diff", float(np.abs(a - b).max()))
for T in (50, 98, 200):
    s.run(None, {"logmel": np.random.randn(1, 1, NMEL, T).astype(np.float32)})   # dynamic length works
t = time.time(); [s.run(None, {"logmel": f}) for _ in range(200)]; ms_model = (time.time() - t) / 200 * 1000
t = time.time(); [logmel_np(fit_window_np(w)) for _ in range(200)]; ms_feat = (time.time() - t) / 200 * 1000
info = {"onnx_mb": os.path.getsize(path) / 1e6, "params": sum(p.numel() for p in net.parameters()), "ops": ops, "parity_max_abs_diff": float(np.abs(a - b).max()), "cpu_ms_model_1thread": ms_model, "cpu_ms_features_numpy": ms_feat}
json.dump(info, open(os.path.join(out, "tiny_info.json"), "w"), indent=1); print(info)

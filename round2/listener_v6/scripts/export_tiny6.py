"""export v6 students (from train_tiny6.py) to ONNX: inputs logmel [1,1,64,T], sid int64 [1]; outputs logprobs [1,48], pcorrect [1]. parity + 1-thread timing.  python export_tiny6.py RUN_DIR OUT_DIR"""
import os, sys, json, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, os.path.expanduser("~/kamal/phonics-model/round2/listener_v4/scripts"))
from tiny5 import *
run, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True)
import onnxruntime as ort, onnx
class W(torch.nn.Module):
    def __init__(s, n): super().__init__(); s.n = n
    def forward(s, x, k): lg, v = s.n(x, k); return torch.log_softmax(lg, -1), torch.sigmoid(v)
info = {}
for n, c in CFG.items():
    fp = os.path.join(run, n + ".pt")
    if not os.path.exists(fp): continue
    sd = torch.load(fp, map_location="cpu"); sd = {k[4:] if k.startswith("net.") else k: v for k, v in sd.items() if not k.startswith("mel.")}
    net = Tiny5(**c); net.load_state_dict(sd); net.eval(); x = torch.randn(1, 1, NMEL, 98); k = torch.tensor([5]); path = os.path.join(out, f"listener_v6_tiny_{n}.onnx")
    torch.onnx.export(W(net), (x, k), path, input_names=["logmel", "sid"], output_names=["logprobs", "pcorrect"], dynamic_axes={"logmel": {3: "T"}}, opset_version=13, dynamo=False)
    onnx.checker.check_model(onnx.load(path)); ops = sorted({q.op_type for q in onnx.load(path).graph.node})
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1; s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    w = np.random.randn(16000).astype(np.float32); f = logmel_np(fit_window_np(w))[None, None]; kk = np.array([5], dtype=np.int64)
    a = s.run(None, {"logmel": f, "sid": kk}); b = W(net).eval()(torch.from_numpy(f), torch.from_numpy(kk)); d = max(float(np.abs(a[0] - b[0].detach().numpy()).max()), float(np.abs(a[1] - b[1].detach().numpy()).max()))
    t = time.time(); [s.run(None, {"logmel": f, "sid": kk}) for _ in range(300)]; ms = (time.time() - t) / 300 * 1000
    t = time.time(); [logmel_np(fit_window_np(w)) for _ in range(300)]; msf = (time.time() - t) / 300 * 1000
    info[n] = {"onnx_mb": os.path.getsize(path) / 1e6, "params": sum(p.numel() for p in net.parameters()), "ops": ops, "parity_max_abs_diff": d, "cpu_ms_model_1thread": ms, "cpu_ms_features_numpy": msf}; print(n, info[n], flush=True)
json.dump(info, open(os.path.join(out, "tiny_info.json"), "w"), indent=1)

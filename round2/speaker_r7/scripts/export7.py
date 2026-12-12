"""Round 7: export acoustic model + a round 7 student vocoder (voc7.GenS, ck from train_voc7.py) as ONE ONNX graph (fp32 and fp16) and check it against PyTorch. Same inputs/outputs as export4.py.
 python export7.py --ac ck/ac_v5a.pt --voc7 ../speaker_r7/ck/s248.pt --out export/final7 --gate -8.5 """
import argparse, os, sys, time, numpy as np, torch, torch.nn as nn
ST = os.path.expanduser("~/kamal/phonics-model/round2/speaker_tiny"); sys.path.insert(0, ST + "/pylibs"); sys.path.insert(0, ST); sys.path.insert(0, os.path.expanduser("~/kamal/phonics-model/round2/speaker_r7/scripts"))
from voc7 import GenS
from common import *
from acoustic import Acoustic
ap = argparse.ArgumentParser(); ap.add_argument("--ac", required=True); ap.add_argument("--voc7", required=True); ap.add_argument("--out", required=True); ap.add_argument("--gate", type=float, default=None, help="log-mel level below which a frame is silent (e.g. -8.5)"); ap.add_argument("--nofp32", action="store_true"); a = ap.parse_args()
ck = torch.load(a.ac, map_location="cpu"); F0 = ck.get("f0", False); am = Acoustic(len(ck["sids"]), len(ck["voices"]), len(ck["methods"]), ck["D"], ck["I"], f0=F0, glide=ck.get("glide", False)); am.load_state_dict(ck["model"]); am.eval()
vc = torch.load(a.voc7, map_location="cpu", weights_only=False); voc = GenS(vc["c"]); voc.load_state_dict(vc["G"]); voc.eval()
MU, SD = ck["MU"], ck["SD"]
class Full(nn.Module):
    def __init__(s): super().__init__(); s.am, s.voc = am, voc
    def forward(s, sid, nfr, voice, meth):
        m, _ = s.am(sid, nfr, voice, meth)
        v = (m[:, NMEL + 1] > 0.5).float(); y = s.voc(m[:, :NMEL] * SD + MU, torch.stack([m[:, NMEL] * v, v], 1))
        if a.gate is not None:   # hard output gate: frames whose predicted loudest mel bin is below the threshold are silenced (smooth 3-frame sigmoid edge)
            lv = (m[:, :NMEL] * SD + MU).max(1).values                      # (B,F)
            g = torch.sigmoid((lv - a.gate) * 3.0)
            g = torch.nn.functional.pad(g, (1, 1), mode="replicate"); g = (g[:, :-2] + g[:, 1:-1] + g[:, 2:]) / 3.0
            gs = torch.nn.functional.interpolate(g.unsqueeze(1), size=y.shape[-1], mode="linear", align_corners=True)[:, 0]
            y = y * gs
        return y[:, :(nfr.sum() - 1) * HOP]
full = Full().eval()
os.makedirs(a.out, exist_ok=True)
ex = (torch.tensor([[3]]), torch.tensor([[40]]), torch.tensor([1]), torch.tensor([0]))
p32 = f"{a.out}/tiny_speaker_fp32.onnx"
torch.onnx.export(full, ex, p32, input_names=["sound_ids", "frames", "voice", "method"], output_names=["wave"], opset_version=17, dynamo=False,
                  dynamic_axes={"sound_ids": {1: "T"}, "frames": {1: "T"}, "wave": {1: "N"}})
import onnx
from onnx import numpy_helper, TensorProto, helper
# fp16 = weights stored as float16, a Cast back to float32 in front of each use (half the file size, fp32 maths, safe for the exp/phase ops)
m16 = onnx.load(p32); new_init, casts = [], []
for t in m16.graph.initializer:
    if t.data_type == TensorProto.FLOAT and int(np.prod(t.dims)) >= 64:
        arr = numpy_helper.to_array(t).astype(np.float16); nt = numpy_helper.from_array(arr, t.name + "__h"); new_init.append(nt)
        casts.append(helper.make_node("Cast", [t.name + "__h"], [t.name], to=TensorProto.FLOAT, name="cast_" + t.name))
    else: new_init.append(t)
del m16.graph.initializer[:]; m16.graph.initializer.extend(new_init)
nodes = list(m16.graph.node); del m16.graph.node[:]; m16.graph.node.extend(casts + nodes)
onnx.save(m16, f"{a.out}/tiny_speaker_fp16.onnx")
# q8 = conv weights stored as int8 + per-output-channel fp32 scale with a DequantizeLinear in front (weight-only int8, maths stay fp32); everything else fp16 as above
def build_q8(path_in, path_out):
    m = onnx.load(path_in); init = {t.name: t for t in m.graph.initializer}; axis = {}
    for n in m.graph.node:
        if n.op_type == "Conv" and n.input[1] in init: axis[n.input[1]] = 0
        if n.op_type == "ConvTranspose" and n.input[1] in init: axis[n.input[1]] = 1
    new, pre = [], []
    for t in m.graph.initializer:
        arr = numpy_helper.to_array(t)
        if t.name in axis and t.data_type == TensorProto.FLOAT:
            ax = axis[t.name]; red = tuple(i for i in range(arr.ndim) if i != ax); sc = np.maximum(np.abs(arr).max(red, keepdims=True), 1e-8) / 127.0
            q = np.clip(np.round(arr / sc), -127, 127).astype(np.int8)
            new += [numpy_helper.from_array(q, t.name + "__q"), numpy_helper.from_array(sc.reshape(-1).astype(np.float32), t.name + "__s")]
            pre.append(helper.make_node("DequantizeLinear", [t.name + "__q", t.name + "__s"], [t.name], axis=ax, name="dq_" + t.name))
        elif t.data_type == TensorProto.FLOAT and int(np.prod(t.dims)) >= 64:
            new.append(numpy_helper.from_array(arr.astype(np.float16), t.name + "__h")); pre.append(helper.make_node("Cast", [t.name + "__h"], [t.name], to=TensorProto.FLOAT, name="cast_" + t.name))
        else: new.append(t)
    del m.graph.initializer[:]; m.graph.initializer.extend(new); nodes = list(m.graph.node); del m.graph.node[:]; m.graph.node.extend(pre + nodes); onnx.save(m, path_out)
build_q8(p32, f"{a.out}/tiny_speaker_q8.onnx")
import onnxruntime as ort
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
rep = {"params_acoustic": count(am), "params_vocoder": count(voc), "params_total": count(am) + count(voc), "vocoder_step": vc.get("step")}
cases = [([[3]], [[40]], 1, 0), ([[10]], [[20]], 2, 0), ([[5]], [[75]], 3, 1), ([[3, 7, 12]], [[30, 12, 45]], 1, 0)]   # last = a 3-sound sequence
for tag in ("fp32", "fp16", "q8"):
    path = f"{a.out}/tiny_speaker_{tag}.onnx"; sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
    rep[f"size_{tag}_MB"] = os.path.getsize(path) / 1e6; diffs = []
    for s_, n_, v_, m_ in cases:
        t = [torch.tensor(x) for x in (s_, n_, [v_], [m_])]
        with torch.no_grad(): ref = full(*t).numpy()
        o = sess.run(None, {"sound_ids": np.array(s_, np.int64), "frames": np.array(n_, np.int64), "voice": np.array([v_], np.int64), "method": np.array([m_], np.int64)})[0]
        diffs.append(float(np.abs(o - ref).max())); assert o.shape == ref.shape, (o.shape, ref.shape)
    rep[f"max_abs_diff_{tag}"] = max(diffs)
    # real-time factor: 0.7 s sound, single thread, median of 20 after 3 warm-ups
    inp = {"sound_ids": np.array([[3]], np.int64), "frames": np.array([[61]], np.int64), "voice": np.array([1], np.int64), "method": np.array([0], np.int64)}
    for _ in range(3): sess.run(None, inp)
    ts = []
    for _ in range(20): t0 = time.perf_counter(); o = sess.run(None, inp)[0]; ts.append(time.perf_counter() - t0)
    rep[f"rtf_{tag}"] = float(np.median(ts) / (o.shape[1] / SR)); rep[f"latency_ms_{tag}"] = float(np.median(ts) * 1000)
import json; json.dump({'sounds': ck['sids'], 'voices': ck['voices'], 'methods': ck['methods'], 'sample_rate': SR, 'hop': HOP, 'note': 'frames = 1 + round(seconds*22050/256); method none = real-recording style, seedvc = converted-voice style'}, open(f'{a.out}/tiny_speaker_meta.json', 'w'), indent=1)
print(json.dumps(rep, indent=1)); json.dump(rep, open(f"{a.out}/export_report.json", "w"), indent=1)

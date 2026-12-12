"""Round 7 export by ONNX surgery (no acoustic checkpoint needed, laptop CPU): cut the public-safe r5 graph (final5 fp16 ONNX, acoustic model ac_v5a) at the vocoder input
(/voc/Concat_output_0 = 80 mel + pitch pair), drop the old 1.43 M vocoder, merge the round 7 student vocoder (voc7.GenS) + the output gate (-8.5) + length trim.
 python3 export_final7.py CK.pt OUTDIR [SUFFIX]      writes tiny_speaker_{fp16,q8}.onnx (+ fp32 for the check), meta, natural_lengths, export_report.json"""
import sys, os, json, time, shutil, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
R = "/home/oye/Documents/free_work/phonics-model/round2"; sys.path.insert(0, f"{R}/speaker_r7/scripts"); sys.path.append("/tmp/claude-1000/s/305642130852/scratchpad/r7/lib")
import onnx, onnx.utils, onnx.compose, onnxruntime as ort
from onnx import numpy_helper, TensorProto, helper
from voc7 import GenS
ck, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True); M5 = f"{R}/speaker_tiny/export/final5"; HOP = 256; SR = 22050
c = torch.load(ck, map_location="cpu", weights_only=False); G = GenS(c["c"]); G.load_state_dict(c["G"]); G.eval()
class B(nn.Module):
    def __init__(s): super().__init__(); s.g = G
    def forward(s, v82):
        mel = v82[:, :80]; y = s.g(mel, v82[:, 80:82]); lv = mel.max(1).values; g = torch.sigmoid((lv + 8.5) * 3.0); g = F.pad(g, (1, 1), mode="replicate"); g = (g[:, :-2] + g[:, 1:-1] + g[:, 2:]) / 3.0
        y = y * F.interpolate(g.unsqueeze(1), size=y.shape[-1], mode="linear", align_corners=True)[:, 0]; return y[:, :(v82.shape[2] - 1) * HOP]
tmp = f"{out}/_tmp"; os.makedirs(tmp, exist_ok=True)
torch.onnx.export(B().eval(), (torch.randn(1, 82, 40),), f"{tmp}/b.onnx", input_names=["v82"], output_names=["wave"], opset_version=17, dynamo=False, dynamic_axes={"v82": {2: "F"}, "wave": {1: "N"}})
IN = ["sound_ids", "frames", "voice", "method"]
onnx.utils.extract_model(f"{M5}/tiny_speaker_fp16.onnx", f"{tmp}/a.onnx", IN, ["/voc/Concat_output_0"])
a = onnx.load(f"{tmp}/a.onnx"); b = onnx.load(f"{tmp}/b.onnx")
mg = onnx.compose.merge_models(a, b, io_map=[("/voc/Concat_output_0", "v82")], prefix1="ac_", prefix2="vc_")
# keep the public names
def rename(m, old, new):
    for n in m.graph.node:
        n.input[:] = [new if x == old else x for x in n.input]; n.output[:] = [new if x == old else x for x in n.output]
    for io in list(m.graph.input) + list(m.graph.output):
        if io.name == old: io.name = new
for k in IN: rename(mg, "ac_" + k, k)
rename(mg, "vc_wave", "wave"); mg.opset_import[0].version = max(o.version for o in mg.opset_import)
p32 = f"{tmp}/m32.onnx"; onnx.save(mg, p32)
def to_fp16(path_in, path_out):   # fp32 weights -> fp16 storage + Cast (already-fp16 tensors from the acoustic part stay)
    m = onnx.load(path_in); new, casts = [], []
    for t in m.graph.initializer:
        if t.data_type == TensorProto.FLOAT and int(np.prod(t.dims)) >= 64:
            new.append(numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float16), t.name + "__h")); casts.append(helper.make_node("Cast", [t.name + "__h"], [t.name], to=TensorProto.FLOAT, name="cast_" + t.name))
        else: new.append(t)
    del m.graph.initializer[:]; m.graph.initializer.extend(new); nodes = list(m.graph.node); del m.graph.node[:]; m.graph.node.extend(casts + nodes); onnx.save(m, path_out)
def to_q8(path_in, path_out):
    m = onnx.load(path_in); init = {t.name: t for t in m.graph.initializer}; axis = {}
    for n in m.graph.node:
        if n.op_type == "Conv" and n.input[1] in init: axis[n.input[1]] = 0
        if n.op_type == "ConvTranspose" and n.input[1] in init: axis[n.input[1]] = 1
    new, pre = [], []
    for t in m.graph.initializer:
        arr = numpy_helper.to_array(t) if t.data_type == TensorProto.FLOAT else None
        if arr is not None and t.name in axis:
            ax = axis[t.name]; red = tuple(i for i in range(arr.ndim) if i != ax); sc = np.maximum(np.abs(arr).max(red, keepdims=True), 1e-8) / 127.0
            new += [numpy_helper.from_array(np.clip(np.round(arr / sc), -127, 127).astype(np.int8), t.name + "__q"), numpy_helper.from_array(sc.reshape(-1).astype(np.float32), t.name + "__s")]
            pre.append(helper.make_node("DequantizeLinear", [t.name + "__q", t.name + "__s"], [t.name], axis=ax, name="dq_" + t.name))
        elif arr is not None and int(np.prod(t.dims)) >= 64:
            new.append(numpy_helper.from_array(arr.astype(np.float16), t.name + "__h")); pre.append(helper.make_node("Cast", [t.name + "__h"], [t.name], to=TensorProto.FLOAT, name="cast_" + t.name))
        else: new.append(t)
    del m.graph.initializer[:]; m.graph.initializer.extend(new); nodes = list(m.graph.node); del m.graph.node[:]; m.graph.node.extend(pre + nodes); onnx.save(m, path_out)
to_fp16(p32, f"{out}/tiny_speaker_fp16.onnx"); to_q8(p32, f"{out}/tiny_speaker_q8.onnx")
# ---- check: vs the PyTorch student on the cut tensor, and the r5 tiny graph on the same sound
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
meta = json.load(open(f"{M5}/tiny_speaker_meta.json")); nat = json.load(open(f"{M5}/natural_lengths.json"))
cut = onnx.load(f"{M5}/tiny_speaker_fp16.onnx"); cut.graph.output.extend([helper.make_tensor_value_info("/voc/Concat_output_0", TensorProto.FLOAT, None)]); onnx.save(cut, f"{tmp}/cut.onnx")
sc = ort.InferenceSession(f"{tmp}/cut.onnx", so, providers=["CPUExecutionProvider"]); rep = {"vocoder_ck": os.path.basename(ck), "vocoder_step": c.get("step"), "vocoder_params": sum(p.numel() for p in G.parameters())}
def inp(sid, fr): return {"sound_ids": np.array([[meta["sounds"].index(sid)]], np.int64), "frames": np.array([[fr]], np.int64), "voice": np.array([meta["voices"].index("alice")], np.int64), "method": np.array([meta["methods"].index("seedvc")], np.int64)}
for tag, path in (("fp32", p32), ("fp16", f"{out}/tiny_speaker_fp16.onnx"), ("q8", f"{out}/tiny_speaker_q8.onnx")):
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"]); d = []
    for sid in ("stop-p", "cons-s", "short-a", "long-e"):
        fr = 1 + round(nat[sid] * SR / HOP); v82 = sc.run(None, inp(sid, fr))[1]
        with torch.no_grad(): ref = B()(torch.tensor(v82)).numpy()
        o = s.run(None, inp(sid, fr))[0]; assert o.shape == ref.shape, (o.shape, ref.shape); d.append(float(np.abs(o - ref).max()))
    rep[f"max_abs_diff_vs_torch_{tag}"] = max(d); rep[f"size_{tag}_MB"] = os.path.getsize(path) / 1e6
    x = inp("short-a", 61)
    for _ in range(3): s.run(None, x)
    ts = []
    for _ in range(15): t0 = time.perf_counter(); o = s.run(None, x)[0]; ts.append(time.perf_counter() - t0)
    rep[f"rtf_{tag}_1thread"] = float(np.median(ts) / (o.shape[1] / SR)); rep[f"latency_ms_{tag}"] = float(np.median(ts) * 1000)
os.remove(f"{out}/tiny_speaker_fp16.onnx.tmp") if os.path.exists(f"{out}/tiny_speaker_fp16.onnx.tmp") else None
shutil.copy(f"{M5}/tiny_speaker_meta.json", f"{out}/tiny_speaker_meta.json"); shutil.copy(f"{M5}/natural_lengths.json", f"{out}/natural_lengths.json")
shutil.rmtree(tmp); json.dump(rep, open(f"{out}/export_report.json", "w"), indent=1); print(json.dumps(rep, indent=1))

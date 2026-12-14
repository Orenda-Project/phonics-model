"""ROUND 9 export (BigVGAN base vocoder, native 8 kHz mel, alias-free replicate padding rewritten as concat so ONNX can export it). Derived from export8.py. Round 8 doc: Round 8 export (spark .venv-a or laptop CPU): acoustic model + student vocoder + fixed pitch-jitter table + output gate -> ONE ONNX graph (fp16 weights, int8-weight variant), checked against PyTorch.
 python -I export8.py CK.pt OUTDIR [--jit 20] [--label TEXT]       CK holds the acoustic model ('model', D, I, dils, ...) and the student vocoder ('G','c') (a round 8 joint checkpoint, or any ck with both)
The jitter is a fixed table of white noise (seed 1234, std = --jit cents, added to ln F0 on voiced frames), the r6 recipe baked into the graph, so the exported speaker is deterministic. Gate -8.5 as in rounds 4-7."""
import sys, os, json, time, shutil, argparse, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
R = os.path.expanduser("~/kamal/phonics-model/round2") if os.path.exists(os.path.expanduser("~/kamal/phonics-model/round2")) else "/home/oye/Documents/free_work/phonics-model/round2"
sys.path.insert(0, f"{R}/speaker_tiny"); sys.path.insert(0, f"{R}/speaker_r9/scripts"); PB = os.environ.get("PRETRAINED", f"{R}/speaker_r7/pretrained"); sys.path.insert(0, f"{PB}/pylib_bigvgan")
import onnx, onnxruntime as ort
from onnx import numpy_helper, TensorProto, helper
from common import NMEL, HOP, SR; from acoustic import Acoustic
import torch.nn.functional as F
from bigvgan.alias_free_activation.torch import resample as _r, filter as _f
def _rep(x, l, r): return torch.cat([x[..., :1].expand(-1, -1, l), x, x[..., -1:].expand(-1, -1, r)], -1)
def _up(self, x):
    C = getattr(self, '_C', None) or int(x.shape[1]); self._C = C; x = _rep(x, self.pad, self.pad); x = self.ratio * F.conv_transpose1d(x, self.filter.expand(C, -1, -1), stride=self.stride, groups=C); return x[..., self.pad_left:-self.pad_right]
def _lp(self, x):
    C = getattr(self, '_C', None) or int(x.shape[1]); self._C = C; x = _rep(x, self.pad_left, self.pad_right); return F.conv1d(x, self.filter.expand(C, -1, -1), stride=self.stride, groups=C)
_r.UpSample1d.forward = _up; _f.LowPassFilter1d.forward = _lp
import bigb9
ap = argparse.ArgumentParser(); ap.add_argument("ck"); ap.add_argument("out"); ap.add_argument("--jit", type=float, default=20.0); ap.add_argument("--label", default=""); ap.add_argument("--gate", type=float, default=-8.5); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True); M5 = f"{R}/speaker_tiny/export/final5"
ck = torch.load(a.ck, map_location="cpu", weights_only=False); am = Acoustic(len(ck["sids"]), len(ck["voices"]), len(ck["methods"]), ck["D"], ck["I"], dils=tuple(ck.get("dils", (1, 2, 4, 1, 2, 4))), f0=True, glide=ck.get("glide", True)); am.load_state_dict(ck["model"]); am.eval()
G = bigb9.BigB("mel8"); G.load_state_dict(ck["G"]); G.eval(); MU, SD = ck["MU"], ck["SD"]
for l in G.net.ups: torch.nn.utils.remove_weight_norm(l[0] if isinstance(l, nn.ModuleList) else l)
for l in G.net.resblocks: l.remove_weight_norm()
torch.nn.utils.remove_weight_norm(G.net.conv_post)
tab = torch.randn(1, 4096, generator=torch.Generator().manual_seed(1234)) * (a.jit * 0.001155)
class Full(nn.Module):
    def __init__(s): super().__init__(); s.am, s.g = am, G; s.register_buffer("jit", tab)
    def forward(s, sid, nfr, voice, meth):
        m, _ = s.am(sid, nfr, voice, meth); mel = m[:, :NMEL] * SD + MU; v = (m[:, NMEL + 1] > 0.5).float(); lf = m[:, NMEL] * v + s.jit[:, :m.shape[2]] * v
        y = s.g(mel, torch.stack([lf, v], 1)); g = torch.sigmoid((mel.max(1).values - a.gate) * 3.0); g = F.pad(g, (1, 1), mode="replicate"); g = (g[:, :-2] + g[:, 1:-1] + g[:, 2:]) / 3.0
        y = y * F.interpolate(g.unsqueeze(1), size=y.shape[-1], mode="linear", align_corners=True)[:, 0]; return y[:, :(nfr.sum() - 1) * HOP]
full = Full().eval()
with torch.no_grad(): full(torch.tensor([[3]]), torch.tensor([[40]]), torch.tensor([1]), torch.tensor([0]))
tmp = f"{a.out}/_tmp"; os.makedirs(tmp, exist_ok=True); p32 = f"{tmp}/m32.onnx"
IN = ["sound_ids", "frames", "voice", "method"]
torch.onnx.export(full, (torch.tensor([[3]]), torch.tensor([[40]]), torch.tensor([1]), torch.tensor([0])), p32, input_names=IN, output_names=["wave"], opset_version=17, dynamo=False, dynamic_axes={"sound_ids": {1: "T"}, "frames": {1: "T"}, "wave": {1: "N"}})
def to_fp16(path_in, path_out):
    m = onnx.load(path_in); new, casts = [], []
    for t in m.graph.initializer:
        if t.data_type == TensorProto.FLOAT and int(np.prod(t.dims)) >= 64: new.append(numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float16), t.name + "__h")); casts.append(helper.make_node("Cast", [t.name + "__h"], [t.name], to=TensorProto.FLOAT, name="cast_" + t.name))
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
            new += [numpy_helper.from_array(np.clip(np.round(arr / sc), -127, 127).astype(np.int8), t.name + "__q"), numpy_helper.from_array(sc.reshape(-1).astype(np.float32), t.name + "__s")]; pre.append(helper.make_node("DequantizeLinear", [t.name + "__q", t.name + "__s"], [t.name], axis=ax, name="dq_" + t.name))
        elif arr is not None and int(np.prod(t.dims)) >= 64: new.append(numpy_helper.from_array(arr.astype(np.float16), t.name + "__h")); pre.append(helper.make_node("Cast", [t.name + "__h"], [t.name], to=TensorProto.FLOAT, name="cast_" + t.name))
        else: new.append(t)
    del m.graph.initializer[:]; m.graph.initializer.extend(new); nodes = list(m.graph.node); del m.graph.node[:]; m.graph.node.extend(pre + nodes); onnx.save(m, path_out)
to_fp16(p32, f"{a.out}/tiny_speaker_fp16.onnx"); to_q8(p32, f"{a.out}/tiny_speaker_q8.onnx")
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1; nat = json.load(open(f"{M5}/natural_lengths.json"))
rep = {"checkpoint": os.path.basename(a.ck), "ck_step": ck.get("step"), "params_acoustic": sum(p.numel() for p in am.parameters()), "params_vocoder": sum(p.numel() for p in G.parameters()), "jitter_cents": a.jit, "gate": a.gate}
def inp(sid, fr, voice="alice"): return {"sound_ids": np.array([[ck["sids"].index(sid)]], np.int64), "frames": np.array([[fr]], np.int64), "voice": np.array([ck["voices"].index(voice)], np.int64), "method": np.array([ck["methods"].index("seedvc")], np.int64)}
for tag, path in (("fp32", p32), ("fp16", f"{a.out}/tiny_speaker_fp16.onnx"), ("q8", f"{a.out}/tiny_speaker_q8.onnx")):
    s = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"]); d = []
    for sid in ("stop-p", "cons-s", "short-a", "long-e", "digraph-sh"):
        fr = 1 + round(nat[sid] * SR / HOP); x = inp(sid, fr)
        with torch.no_grad(): ref = full(*[torch.tensor(v) for v in x.values()]).numpy()
        o = s.run(None, x)[0]; assert o.shape == ref.shape, (o.shape, ref.shape); d.append(float(np.abs(o - ref).max()))
    rep[f"max_abs_diff_vs_torch_{tag}"] = max(d); rep[f"size_{tag}_MB"] = os.path.getsize(path) / 1e6; x = inp("short-a", 61)
    for _ in range(3): s.run(None, x)
    ts = []
    for _ in range(15): t0 = time.perf_counter(); o = s.run(None, x)[0]; ts.append(time.perf_counter() - t0)
    rep[f"rtf_{tag}_1thread"] = float(np.median(ts) / (o.shape[1] / SR)); rep[f"latency_ms_{tag}"] = float(np.median(ts) * 1000)
shutil.copy(f"{M5}/natural_lengths.json", f"{a.out}/natural_lengths.json"); shutil.rmtree(tmp)
meta = {"sounds": ck["sids"], "voices": ck["voices"], "methods": ck["methods"], "sample_rate": SR, "hop": HOP, "note": "frames = 1 + round(seconds*22050/256); use voice alice + method seedvc (converted-voice style). Pitch jitter table (fixed seed) and output gate are inside the graph.", "round9": {"label": a.label, "acoustic": f"D={ck['D']} I={ck['I']} dils={list(ck.get('dils', (1, 2, 4, 1, 2, 4)))}", "vocoder": f"HiFi-GAN V1 layout student, width {ck['c']}", "train_args": {k: v for k, v in ck["args"].items() if k in ("name", "steps", "lr", "init", "joint", "public", "gan_w", "ac_w", "jit", "anchor", "data")}}}
json.dump(meta, open(f"{a.out}/tiny_speaker_meta.json", "w"), indent=1); json.dump(rep, open(f"{a.out}/export_report.json", "w"), indent=1); print(json.dumps(rep, indent=1))

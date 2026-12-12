"""Round 5 export: acoustic (v5) + vocoder (r5 'G' or r4 'voc' checkpoint) as ONE deterministic ONNX graph (fp32 + fp16-weights), with gate and optional F0 smoothing inside.
 python -I export5.py --ac ../speaker_tiny/ck/ac_v5a.pt --voc ck/a1x.pt --out ../speaker_tiny/export/final5 [--gate -8.5] [--f0smooth 15]
Inputs sound_ids (1,T) int64, frames (1,T) int64 (frames = 1 + round(seconds*22050/256)), voice (1,) int64, method (1,) int64 -> wave (1,N) float32 at 22.05 kHz."""
import argparse, os, sys, time, json, numpy as np, torch, torch.nn as nn, torch.nn.functional as F
R = os.path.expanduser("~/kamal/phonics-model"); H = f"{R}/round2/speaker_r5"; ST = f"{R}/round2/speaker_tiny"
sys.path.insert(0, f"{H}/scripts"); sys.path.insert(0, ST); sys.path.insert(0, f"{ST}/pylibs")
from voc_lib import *
from acoustic import Acoustic
NMEL = 80
ap = argparse.ArgumentParser(); ap.add_argument("--ac", required=True); ap.add_argument("--voc", required=True); ap.add_argument("--out", required=True); ap.add_argument("--gate", type=float, default=-8.5); ap.add_argument("--f0smooth", type=int, default=0); a = ap.parse_args()
ck = torch.load(a.ac, map_location="cpu"); am = Acoustic(len(ck["sids"]), len(ck["voices"]), len(ck["methods"]), ck["D"], ck["I"], f0=True, glide=ck.get("glide", False)); am.load_state_dict(ck["model"]); am.eval()
vc = torch.load(a.voc, map_location="cpu")
if "G" in vc:
    ar = vc["args"]; kw = dict(D=ar["D"], I=ar["I"], L=ar["L"], harm=not ar["noharm"]) if ar["arch"] == "vocos" else {"ch0": ar["ch0"]}; voc = build(ar["arch"], ar["nmel"], **kw); voc.load_state_dict(vc["G"])
    for m in voc.modules():
        try: torch.nn.utils.remove_weight_norm(m)
        except Exception: pass
else:
    sys.path.insert(0, ST); from vocf0 import VocoderF0; voc = VocoderF0(harm=vc.get("harm", False)); voc.load_state_dict(vc["voc"])
voc.eval(); MU, SD = ck["MU"], ck["SD"]
def smooth(lf0, v, K):
    k = K | 1; num = F.avg_pool1d((lf0 * v).unsqueeze(1), k, 1, k // 2, count_include_pad=False)[:, 0]; den = F.avg_pool1d(v.unsqueeze(1), k, 1, k // 2, count_include_pad=False)[:, 0]
    return num / den.clamp(min=1e-3) * v
class Full(nn.Module):
    def __init__(s): super().__init__(); s.am, s.voc = am, voc
    def forward(s, sid, nfr, voice, meth):
        m, _ = s.am(sid, nfr, voice, meth); v = (m[:, NMEL + 1] > 0.5).float(); lf0 = m[:, NMEL] * v
        if a.f0smooth: lf0 = smooth(lf0, v, a.f0smooth)
        y = s.voc(m[:, :NMEL] * SD + MU, torch.stack([lf0, v], 1))
        lv = (m[:, :NMEL] * SD + MU).max(1).values; g = torch.sigmoid((lv - a.gate) * 3.0); g = F.pad(g, (1, 1), mode="replicate"); g = (g[:, :-2] + g[:, 1:-1] + g[:, 2:]) / 3.0
        y = y * F.interpolate(g.unsqueeze(1), size=y.shape[-1], mode="linear", align_corners=True)[:, 0] if y.shape[-1] >= 1 else y
        n = (nfr.sum() - 1) * HOP
        return y[:, :n]
full = Full().eval(); os.makedirs(a.out, exist_ok=True); p32 = f"{a.out}/tiny_speaker_fp32.onnx"
ex = (torch.tensor([[3]]), torch.tensor([[40]]), torch.tensor([1]), torch.tensor([0]))
torch.onnx.export(full, ex, p32, input_names=["sound_ids", "frames", "voice", "method"], output_names=["wave"], opset_version=17, dynamo=False, dynamic_axes={"sound_ids": {1: "T"}, "frames": {1: "T"}, "wave": {1: "N"}})
import onnx
from onnx import numpy_helper, TensorProto, helper
m16 = onnx.load(p32); new_init, casts = [], []
for t in m16.graph.initializer:
    if t.data_type == TensorProto.FLOAT and int(np.prod(t.dims)) >= 64:
        arr = numpy_helper.to_array(t).astype(np.float16); new_init.append(numpy_helper.from_array(arr, t.name + "__h")); casts.append(helper.make_node("Cast", [t.name + "__h"], [t.name], to=TensorProto.FLOAT, name="cast_" + t.name))
    else: new_init.append(t)
del m16.graph.initializer[:]; m16.graph.initializer.extend(new_init); nodes = list(m16.graph.node); del m16.graph.node[:]; m16.graph.node.extend(casts + nodes); onnx.save(m16, f"{a.out}/tiny_speaker_fp16.onnx")
import onnxruntime as ort
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
rep = {"params_acoustic": count(am), "params_vocoder": count(voc), "params_total": count(am) + count(voc), "vocoder_arch": (vc.get("args", {}) or {}).get("arch", "vocos(r4)"), "f0smooth": a.f0smooth, "gate": a.gate, "vocoder_ckpt": os.path.basename(a.voc), "acoustic_ckpt": os.path.basename(a.ac), "voc_step": vc.get("step")}
cases = [([[3]], [[40]], 1, 0), ([[10]], [[20]], 2, 0), ([[5]], [[75]], 3, 1), ([[3, 7, 12]], [[30, 12, 45]], 1, 0)]
for tag in ("fp32", "fp16"):
    path = f"{a.out}/tiny_speaker_{tag}.onnx"; sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"]); rep[f"size_{tag}_MB"] = os.path.getsize(path) / 1e6; diffs = []; same = True
    for s_, n_, v_, m_ in cases:
        t = [torch.tensor(x) for x in (s_, n_, [v_], [m_])]
        with torch.no_grad(): ref = full(*t).numpy()
        feed = {"sound_ids": np.array(s_, np.int64), "frames": np.array(n_, np.int64), "voice": np.array([v_], np.int64), "method": np.array([m_], np.int64)}
        o = sess.run(None, feed)[0]; o2 = sess.run(None, feed)[0]; same &= bool(np.array_equal(o, o2)); diffs.append(float(np.abs(o - ref).max())); assert o.shape == ref.shape, (o.shape, ref.shape)
    rep[f"max_abs_diff_{tag}"] = max(diffs); rep[f"deterministic_{tag}"] = same
    inp = {"sound_ids": np.array([[3]], np.int64), "frames": np.array([[61]], np.int64), "voice": np.array([1], np.int64), "method": np.array([0], np.int64)}
    for _ in range(3): sess.run(None, inp)
    ts = []
    for _ in range(20): t0 = time.perf_counter(); o = sess.run(None, inp)[0]; ts.append(time.perf_counter() - t0)
    rep[f"latency_ms_{tag}_0.7s_1thread"] = float(np.median(ts) * 1000); rep[f"rtf_{tag}"] = float(np.median(ts) / (o.shape[1] / SR))
json.dump({"sounds": ck["sids"], "voices": ck["voices"], "methods": ck["methods"], "sample_rate": SR, "hop": HOP, "note": "frames = 1 + round(seconds*22050/256); method none = real-recording style, seedvc = converted-voice style (use seedvc with voice alice)"}, open(f"{a.out}/tiny_speaker_meta.json", "w"), indent=1)
print(json.dumps(rep, indent=1)); json.dump(rep, open(f"{a.out}/export_report.json", "w"), indent=1)

"""Size + speed + similarity of fp16 / int8 copies of a Piper ONNX. venv-piper or venv-a. usage: quant.py ONNX OUTPREFIX [ids.json]"""
import sys, os, json, time, numpy as np, onnx, onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
src, pref = sys.argv[1:3]; SPd = os.path.expanduser("~/kamal/phonics-model/round2/speaker_piper")
ids = json.load(open(f"{SPd}/scripts/{sys.argv[3] if len(sys.argv) > 3 else 'ids2.json'}"))
out = {}
# int8 dynamic (MatMul/Gemm weights; Conv not supported by dynamic on all builds, try)
try:
    quantize_dynamic(src, pref + "_int8.onnx", weight_type=QuantType.QInt8, op_types_to_quantize=["MatMul", "Gemm"]); out["int8_matmul"] = pref + "_int8.onnx"
except Exception as e: print("int8 matmul failed", str(e)[:100])
try:
    quantize_dynamic(src, pref + "_int8c.onnx", weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul", "Gemm", "Conv", "ConvTranspose"]); out["int8_conv"] = pref + "_int8c.onnx"
except Exception as e: print("int8 conv failed", str(e)[:100])
try:
    from onnxconverter_common import float16
    m = onnx.load(src); m16 = float16.convert_float_to_float16(m, keep_io_types=True); onnx.save(m16, pref + "_fp16.onnx"); out["fp16"] = pref + "_fp16.onnx"
except Exception as e: print("fp16 failed", str(e)[:100])
base = ort.InferenceSession(src, providers=["CPUExecutionProvider"])
def run(s, i, ns=0.0, ls=1.0, nw=0.0):
    return s.run(None, {"input": np.array([i], dtype=np.int64), "input_lengths": np.array([len(i)], dtype=np.int64), "scales": np.array([ns, ls, nw], dtype=np.float32)})[0].squeeze().astype(np.float32)
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
for k, p in {"fp32": src, **out}.items():
    try:
        s = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"]); t0 = time.time(); tot = 0; cors = []
        for sid, i in list(ids.items()):
            y = run(s, i); y0 = run(base, i); tot += len(y) / 22050
            n = min(len(y), len(y0)); cors.append(float(np.corrcoef(y[:n], y0[:n])[0, 1]) if n > 100 else 0)
        el = time.time() - t0
        print(f"{k:12s} size {os.path.getsize(p)/1e6:6.1f} MB  RTF(1 thread) {el/tot:.3f}  mean wave corr vs fp32 {np.nanmean(cors):.3f}  len ratio {tot:.1f}s")
    except Exception as e: print(k, "run failed", str(e)[:120])

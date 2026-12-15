"""int8 export + size + real-time factor on ONE CPU thread for a multi-speaker Piper ONNX. usage: qrtf10.py ONNX OUT_PREFIX   (venv-piper)"""
import sys, os, json, time, numpy as np, onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
src, pref = sys.argv[1:3]; R = os.path.expanduser("~/kamal/phonics-model"); ids = json.load(open(f"{R}/round2/speaker_piper/scripts/ids2.json"))
cfg = json.load(open(src + ".json"))["speaker_id_map"]; spk = cfg["vctk_p225"]; res = {}
quantize_dynamic(src, pref + "_int8.onnx", weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul", "Gemm", "Conv", "ConvTranspose"])
import shutil; shutil.copy(src + ".json", pref + "_int8.onnx.json")
so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
for k, p in (("fp32", src), ("int8", pref + "_int8.onnx")):
    s = ort.InferenceSession(p, so, providers=["CPUExecutionProvider"]); t = a = 0
    for sid, b in list(ids.items())[:20]:
        i = b[:2] + [250, 0] + b[2:]; t0 = time.time()
        y = s.run(None, {"input": np.array([i], dtype=np.int64), "input_lengths": np.array([len(i)], dtype=np.int64), "scales": np.array([0.3, 1.0, 0.0], dtype=np.float32), "sid": np.array([spk], dtype=np.int64)})[0].squeeze()
        t += time.time() - t0; a += len(y) / 22050
    res[k] = {"MB": round(os.path.getsize(p) / 1e6, 1), "rtf_1thread": round(t / a, 3)}
print(json.dumps(res))

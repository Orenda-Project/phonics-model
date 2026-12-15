"""Bake one speaker into a multi-speaker Piper ONNX (sid becomes a constant, ORT constant folding removes emb_g and the speaker-conditioning convs), then int8. usage: fold_sid10.py ONNX SPEAKER OUT_PREFIX"""
import sys, os, json, time, numpy as np, onnx, onnxruntime as ort
from onnx import numpy_helper
from onnxruntime.quantization import quantize_dynamic, QuantType
src, spk, pref = sys.argv[1:4]; sid = json.load(open(src + ".json"))["speaker_id_map"][spk]
m = onnx.load(src); inp = [i for i in m.graph.input if i.name == "sid"][0]; m.graph.input.remove(inp)
m.graph.initializer.append(numpy_helper.from_array(np.array([sid], dtype=np.int64), "sid")); onnx.save(m, pref + "_pre.onnx")
so = ort.SessionOptions(); so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC; so.optimized_model_filepath = pref + "_fold.onnx"
ort.InferenceSession(pref + "_pre.onnx", so, providers=["CPUExecutionProvider"])
quantize_dynamic(pref + "_fold.onnx", pref + "_fold_int8.onnx", weight_type=QuantType.QUInt8, op_types_to_quantize=["MatMul", "Gemm", "Conv", "ConvTranspose"])
R = os.path.expanduser("~/kamal/phonics-model"); ids = json.load(open(f"{R}/round2/speaker_piper/scripts/ids2.json")); o1 = ort.SessionOptions(); o1.intra_op_num_threads = 1; o1.inter_op_num_threads = 1
for p in (pref + "_fold.onnx", pref + "_fold_int8.onnx"):
    s = ort.InferenceSession(p, o1, providers=["CPUExecutionProvider"]); t = a = 0
    for sd, b in list(ids.items())[:20]:
        i = b[:2] + [250, 0] + b[2:]; t0 = time.time()
        y = s.run(None, {"input": np.array([i], dtype=np.int64), "input_lengths": np.array([len(i)], dtype=np.int64), "scales": np.array([0.3, 1.0, 0.0], dtype=np.float32)})[0].squeeze(); t += time.time() - t0; a += len(y) / 22050
    print(os.path.basename(p), round(os.path.getsize(p) / 1e6, 1), "MB", "rtf", round(t / a, 3), flush=True)

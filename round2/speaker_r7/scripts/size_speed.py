"""Size and CPU speed of vocoders (vocoder only, mel [+ pitch] -> wave), ONNX, single thread, one 0.5 s clip (44 mel frames), median of 15 runs after 3 warm-ups. spark .venv-a
 python -I size_speed.py NAME...      NAME = hifigan_uni | bigvgan_base | s176 | s248 | s352 | s496 (ck/<name>.pt)
Writes res/size_speed.json (appended). Size = fp16 weights file (weights stored as fp16, Cast to fp32 at use) and weight-only int8 estimate (1 byte per weight + 4 bytes per output channel scale; the int8 quality is simulated in ceiling.py / cs_student.py --q8, the speed of true int8 conv is measured only where ONNX Runtime accepts it)."""
import os, sys, json, time, numpy as np, torch
sys.path.insert(0, os.path.expanduser("~/kamal/phonics-model/round2/speaker_tiny/pylibs"))
import onnx, onnxruntime as ort
from onnx import numpy_helper, TensorProto, helper
R = os.path.expanduser("~/kamal/phonics-model"); D2 = f"{R}/round2"; H7 = f"{D2}/speaker_r7"; P = f"{H7}/pretrained"
sys.path.insert(0, f"{P}/pylib_bigvgan"); sys.path.append(f"{D2}/speaker_r4/pylib_mpl"); sys.path.insert(0, f"{H7}/scripts")
from voc7 import GenS


def to_fp16(path, out):
    m = onnx.load(path); new, casts = [], []
    for t in m.graph.initializer:
        if t.data_type == TensorProto.FLOAT and int(np.prod(t.dims)) >= 64:
            nt = numpy_helper.from_array(numpy_helper.to_array(t).astype(np.float16), t.name + "__h"); new.append(nt)
            casts.append(helper.make_node("Cast", [t.name + "__h"], [t.name], to=TensorProto.FLOAT, name="cast_" + t.name))
        else: new.append(t)
    del m.graph.initializer[:]; m.graph.initializer.extend(new); nodes = list(m.graph.node); del m.graph.node[:]; m.graph.node.extend(casts + nodes); onnx.save(m, out)


def get(name):
    if name == "hifigan_uni":
        from hifigan_model import load_hifigan
        G, h = load_hifigan(f"{P}/hf_csdc-atl__hifigan-universal_v1", "cpu"); return G, (torch.randn(1, 80, 44),), ["mel"]
    if name == "bigvgan_base":
        import bigvgan; from bigvgan.env import AttrDict
        d = f"{P}/hf_nvidia__bigvgan_base_22khz_80band"; h = AttrDict(json.load(open(f"{d}/config.json"))); m = bigvgan.BigVGAN(h, use_cuda_kernel=False)
        m.load_state_dict(torch.load(f"{d}/bigvgan_generator.pt", map_location="cpu", weights_only=False)["generator"]); m.remove_weight_norm(); return m.eval(), (torch.randn(1, 80, 44),), ["mel"]
    c = torch.load(f"{H7}/ck/{name}.pt", map_location="cpu", weights_only=False); G = GenS(c["c"]); G.load_state_dict(c["G"]); return G.eval(), (torch.randn(1, 80, 44), torch.randn(1, 2, 44)), ["mel", "f0"]


if __name__ == "__main__":
    res = json.load(open(f"{H7}/res/size_speed.json")) if os.path.exists(f"{H7}/res/size_speed.json") else {}
    for name in sys.argv[1:]:
        G, ex, inn = get(name); params = sum(p.numel() for p in G.parameters()); wq = sum(p.numel() + 4 * p.shape[0] for p in G.parameters() if p.dim() > 1) + sum(4 * p.numel() for p in G.parameters() if p.dim() <= 1)
        d = f"{H7}/onnx_tmp"; os.makedirs(d, exist_ok=True); p32 = f"{d}/{name}_fp32.onnx"; r = {"params_M": params / 1e6, "fp16_MB": params * 2 / 1e6, "int8_weightonly_MB_est": wq / 1e6}
        try:
            torch.onnx.export(G, ex, p32, input_names=inn, output_names=["wave"], opset_version=17, dynamo=False, dynamic_axes={k: {2: "T"} for k in inn})
            p16 = f"{d}/{name}_fp16.onnx"; to_fp16(p32, p16); r["onnx_fp16_file_MB"] = os.path.getsize(p16) / 1e6
            so = ort.SessionOptions(); so.intra_op_num_threads = 1; so.inter_op_num_threads = 1
            for tag, pp in (("fp32", p32), ("fp16w", p16)):
                s = ort.InferenceSession(pp, so, providers=["CPUExecutionProvider"]); feed = {k: v.numpy() for k, v in zip(inn, ex)}
                for _ in range(3): s.run(None, feed)
                ts = []
                for _ in range(15): t0 = time.perf_counter(); o = s.run(None, feed)[0]; ts.append(time.perf_counter() - t0)
                r[f"cpu_1thread_ms_{tag}"] = float(np.median(ts) * 1000); r["clip_s"] = o.shape[-1] / 22050; r[f"rtf_{tag}"] = float(np.median(ts) / (o.shape[-1] / 22050))
            try:
                from onnxruntime.quantization import quantize_dynamic, QuantType
                pq = f"{d}/{name}_q8.onnx"; quantize_dynamic(p32, pq, weight_type=QuantType.QInt8); r["onnx_q8_file_MB"] = os.path.getsize(pq) / 1e6
                s = ort.InferenceSession(pq, so, providers=["CPUExecutionProvider"]); feed = {k: v.numpy() for k, v in zip(inn, ex)}
                for _ in range(3): s.run(None, feed)
                ts = []
                for _ in range(15): t0 = time.perf_counter(); s.run(None, feed); ts.append(time.perf_counter() - t0)
                r["cpu_1thread_ms_q8_dynamic"] = float(np.median(ts) * 1000)
            except Exception as e: r["q8_error"] = str(e)[:120]
        except Exception as e: r["error"] = str(e)[:200]
        res[name] = r; print(name, json.dumps(r), flush=True)
        json.dump(res, open(f"{H7}/res/size_speed.json", "w"), indent=1)

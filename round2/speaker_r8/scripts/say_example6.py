"""Say one sound with the round 6 tiny speaker (real-recordings fine-tune + sharper mel).  python say_example.py stop-b out.wav [voice] [seconds] [method]
Default voice rd_r001 (ReadingCraft style; internal-only data, see RESULTS), method none (real-recording style). Default seconds = natural_lengths.json. Hard output gate inside the model."""
import sys, json, os, numpy as np, onnxruntime as ort, soundfile as sf
h = os.path.dirname(os.path.abspath(__file__)); m = json.load(open(h + "/tiny_speaker_meta.json")); nat = json.load(open(h + "/natural_lengths.json"))
sid, out = sys.argv[1], sys.argv[2]; voice = sys.argv[3] if len(sys.argv) > 3 else "rd_r001"; sec = float(sys.argv[4]) if len(sys.argv) > 4 else nat[sid]; method = sys.argv[5] if len(sys.argv) > 5 else "none"
s = ort.InferenceSession(h + "/tiny_speaker_fp16.onnx", providers=["CPUExecutionProvider"])
y = s.run(None, {"sound_ids": np.array([[m["sounds"].index(sid)]], np.int64), "frames": np.array([[1 + round(sec * m["sample_rate"] / m["hop"])]], np.int64), "voice": np.array([m["voices"].index(voice)], np.int64), "method": np.array([m["methods"].index(method)], np.int64)})[0][0]
sf.write(out, y, m["sample_rate"]); print(out, len(y) / m["sample_rate"], "s")

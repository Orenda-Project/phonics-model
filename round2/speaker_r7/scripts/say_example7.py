"""Say one sound with the round 7 tiny speaker.  python say_example.py stop-b out.wav [voice] [seconds] [method] [fp16|q8|fp32]
Round 7 = the round 5 acoustic model (public-safe) + a new, larger vocoder (HiFi-GAN-style, mel + pitch in; see tiny_speaker_meta.json for size and licence).
Default voice alice, method seedvc (the public-safe voice). Default seconds = natural_lengths.json. A hard output gate inside the model silences before onset and after release.
fp16 = weights stored as fp16 (maths in fp32); q8 = conv weights stored as int8 with per-channel scales (about half the file, same maths in fp32)."""
import sys, json, os, numpy as np, onnxruntime as ort, soundfile as sf
h = os.path.dirname(os.path.abspath(__file__)); m = json.load(open(h + "/tiny_speaker_meta.json")); nat = json.load(open(h + "/natural_lengths.json"))
sid, out = sys.argv[1], sys.argv[2]; voice = sys.argv[3] if len(sys.argv) > 3 else m.get("default_voice", "alice"); sec = float(sys.argv[4]) if len(sys.argv) > 4 else nat[sid]
method = sys.argv[5] if len(sys.argv) > 5 else m.get("default_method", "seedvc"); fmt = sys.argv[6] if len(sys.argv) > 6 else "fp16"
so = ort.SessionOptions(); so.intra_op_num_threads = 1
s = ort.InferenceSession(f"{h}/tiny_speaker_{fmt}.onnx", so, providers=["CPUExecutionProvider"])
y = s.run(None, {"sound_ids": np.array([[m["sounds"].index(sid)]], np.int64), "frames": np.array([[1 + round(sec * m["sample_rate"] / m["hop"])]], np.int64), "voice": np.array([m["voices"].index(voice)], np.int64), "method": np.array([m["methods"].index(method)], np.int64)})[0][0]
sf.write(out, y, m["sample_rate"]); print(out, len(y) / m["sample_rate"], "s")

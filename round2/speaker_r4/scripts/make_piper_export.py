"""Build speaker_piper/export/piper_phonics_r2b_int8_r4.onnx (+ .json) and recipe_r4.json + say_r4.py (spark, .venv-a). The weights are the r2b int8 weights: round 4 changed the RECIPE (stop length scale x0.35, output gate), not the network."""
import os, json, shutil
R = os.path.expanduser("~/kamal/phonics-model"); SP = f"{R}/round2/speaker_piper"; EX = f"{SP}/export"
shutil.copyfile(f"{SP}/quant/r2b4000_int8c.onnx", f"{EX}/piper_phonics_r2b_int8_r4.onnx"); shutil.copyfile(f"{SP}/quant/r2b4000_int8c.onnx.json", f"{EX}/piper_phonics_r2b_int8_r4.onnx.json")
st = json.load(open(f"{SP}/out/r2b4000int8/settings_final.json")); ids = json.load(open(f"{SP}/scripts/ids2.json"))
inv = {l.split("\t")[0]: l.split("\t")[3] for l in open(f"{R}/inventory/en.tsv").read().splitlines()[1:]}
UNV = ["cons-f", "cons-s", "digraph-sh", "digraph-th-quiet", "cons-h", "extra-x"]
ls = {s: v * (0.35 if inv[s] in ("stop", "stop_like") else 1.0) for s, v in st["ls"].items()}
json.dump({"note": "round 4 recipe for piper_phonics_r2b_int8_r4.onnx. scales = [noise_scale, length_scale, noise_w]. Stops (p b t d ck g j ch) use 0.35 x the round-2 length scale (round 2: 0.28-0.48 s with a 190-315 ms voiced tail; round 4: about 0.19 s active, tail under 100 ms). Output gate: gate() in say_r4.py.",
           "ids": ids, "length_scale": ls, "unvoiced_fricative_sounds": UNV, "noise": {"default": [0.0, 0.0], "unvoiced_fricative": [0.667, 0.3]}, "stop_sounds": [s for s in ls if inv[s] in ("stop", "stop_like")]}, open(f"{EX}/recipe_r4.json", "w"))
shutil.copyfile(f"{R}/round2/speaker_r4/scripts/r4gate.py", f"{EX}/r4gate.py")
open(f"{EX}/say_r4.py", "w").write('''"""Say one phonics sound with the round 4 Piper recipe.  python say_r4.py stop-b out.wav [--stop_total 0.45]
needs: onnxruntime numpy soundfile; files next to this script: piper_phonics_r2b_int8_r4.onnx, recipe_r4.json, r4gate.py.
--stop_total S: pad stops (p b t d ck g j ch) with silence at the end to S seconds (the teacher ruling is 0.4-0.5 s; the sound itself stays about 0.2 s)."""
import sys, os, json, numpy as np, onnxruntime as ort, soundfile as sf
here = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, here); from r4gate import gate
sid, out = sys.argv[1], sys.argv[2]; r = json.load(open(f"{here}/recipe_r4.json")); sess = ort.InferenceSession(f"{here}/piper_phonics_r2b_int8_r4.onnx", providers=["CPUExecutionProvider"])
ns, nw = r["noise"]["unvoiced_fricative"] if sid in r["unvoiced_fricative_sounds"] else r["noise"]["default"]; ids = r["ids"][sid]; np.random.seed(0)
y = sess.run(None, {"input": np.array([ids], np.int64), "input_lengths": np.array([len(ids)], np.int64), "scales": np.array([ns, r["length_scale"][sid], nw], np.float32)})[0].squeeze()
y = gate(y, 22050)
if "--stop_total" in sys.argv and sid in r["stop_sounds"]:
    n = int(float(sys.argv[sys.argv.index("--stop_total") + 1]) * 22050); y = np.pad(y, (0, max(0, n - len(y))))
sf.write(out, y, 22050); print(out, len(y) / 22050, "s")
''')
print(os.listdir(EX))

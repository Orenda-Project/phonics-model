"""Piper r2b: synthesise all 47 sounds with different noise settings / model files (CPU, .venv-a). Writes speaker_r4/audio/piper_<tag>/<sid>.wav and clips_piper_<tag>.jsonl
usage: piper_sweep.py TAG ONNX NS_VOICED NW_VOICED [NS_UNV NW_UNV] [--lenmult stop=0.5]
Same recipe as crosstest/synth_all.py: ids2.json, per-sound length scale from settings_r2b_int8.json (field ls), classes from settings_final.json; voiced classes get NS_VOICED/NW_VOICED instead of 0/0."""
import os, sys, json, numpy as np, onnxruntime as ort, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from r4gate import gate
R = os.path.expanduser("~/kamal/phonics-model"); SP = f"{R}/round2/speaker_piper"; D2 = f"{R}/round2"
tag, onnx, nsv, nwv = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4]); nsu, nwu = (float(sys.argv[5]), float(sys.argv[6])) if len(sys.argv) > 6 and not sys.argv[5].startswith("--") else (0.667, 0.3)
stopmult = 1.0
for a in sys.argv:
    if a.startswith("--stoplen="): stopmult = float(a.split("=")[1])
ids = json.load(open(f"{SP}/scripts/ids2.json")); st = json.load(open(f"{SP}/out/r2b4000int8/settings_final.json")); sids = json.load(open(f"{D2}/listener/sids.json"))
inv = {l.split("\t")[0]: l.split("\t")[3] for l in open(f"{R}/inventory/en.tsv").read().splitlines()[1:]}
UNV = {"cons-f", "cons-s", "digraph-sh", "digraph-th-quiet", "cons-h", "extra-x"}
sess = ort.InferenceSession(onnx if onnx.startswith("/") else f"{SP}/{onnx}", providers=["CPUExecutionProvider"]); d = f"{D2}/speaker_r4/audio/piper_{tag}"; os.makedirs(d, exist_ok=True); rows = []
for s in sids:
    unv = s in UNV; ns, nw = (nsu, nwu) if unv else (nsv, nwv); ls = st["ls"][s] * (stopmult if inv[s] in ("stop", "stop_like") else 1.0)
    np.random.seed(0)
    y = sess.run(None, {"input": np.array([ids[s]], np.int64), "input_lengths": np.array([len(ids[s])], np.int64), "scales": np.array([ns, ls, nw], np.float32)})[0].squeeze()
    if "--gate" in sys.argv: y = gate(y, 22050)
    sf.write(f"{d}/{s}.wav", y, 22050); rows.append({"row": f"piper_{tag}", "sid": s, "path": f"{d}/{s}.wav"})
open(f"{D2}/speaker_r4/clips_piper_{tag}.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows)); print(tag, len(rows))

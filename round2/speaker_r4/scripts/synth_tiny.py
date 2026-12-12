"""Synthesise all 47 sounds with a tiny-speaker ONNX file for several voices, ready for score.sh. Run on spark with .venv-a, cwd anywhere.
  synth_tiny.py --onnx export/final4/tiny_speaker_fp16.onnx --tag r9 [--lens piper|natural|stop045] [--voices alice v01 v03 v08] [--method seedvc]
Lengths:  piper   = the Piper r2b clip length per sound (exactly what the cross-test used: crosstest/synth_all.py)
          natural = median length of the sound's training clips (items6.pkl; stops are the re-cut length)
          stop045 = natural, but stops (p b t d ck g j ch) 0.45 s (teacher ruling 0.4-0.5 s)
Writes round2/speaker_r4/audio/<tag>_<lens>/<voice>/<sid>.wav and clips jsonl (rows tiny_<tag>_<lens>_<voice>)."""
import os, sys, json, argparse, numpy as np, onnxruntime as ort, soundfile as sf
R = os.path.expanduser("~/kamal/phonics-model"); D2 = f"{R}/round2"; ST = f"{D2}/speaker_tiny"
ap = argparse.ArgumentParser(); ap.add_argument("--onnx", required=True); ap.add_argument("--tag", required=True); ap.add_argument("--lens", default="piper"); ap.add_argument("--voices", nargs="+", default=["alice", "v01", "v03", "v08"]); ap.add_argument("--method", default="seedvc"); ap.add_argument("--meta", default=None)
ap.add_argument("--items", default="data/items6.pkl"); a = ap.parse_args()
onnx_path = a.onnx if a.onnx.startswith("/") else f"{ST}/{a.onnx}"
meta = json.load(open(a.meta or os.path.join(os.path.dirname(onnx_path), "tiny_speaker_meta.json"))); sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
sids = json.load(open(f"{D2}/listener/sids.json")); STOPS = {"stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"}
cache = f"{D2}/speaker_r4/natural_lengths.json"
if a.lens == "piper":
    tab = json.load(open(f"{D2}/speaker_piper/out/r2b4000int8/table.json")); L = {s: tab[s]["m"]["dur"] for s in sids}
else:
    if not os.path.exists(cache):
        import pickle; d = pickle.load(open(f"{ST}/{a.items}", "rb")); import collections; g = collections.defaultdict(list)
        for i in d["items"]:
            if i["split"] == "train": g[i["sid"]].append(len(i["wav"]) / 22050)
        json.dump({s: float(np.median(v)) for s, v in g.items()}, open(cache, "w"), indent=1)
    nat = json.load(open(cache)); L = {s: (0.45 if (a.lens == "stop045" and s in STOPS) else nat[s]) for s in sids}
rows = []
for v in a.voices:
    d = f"{D2}/speaker_r4/audio/{a.tag}_{a.lens}/{v}"; os.makedirs(d, exist_ok=True)
    for s in sids:
        fr = 1 + round(L[s] * meta["sample_rate"] / meta["hop"])
        y = sess.run(None, {"sound_ids": np.array([[meta["sounds"].index(s)]], np.int64), "frames": np.array([[fr]], np.int64), "voice": np.array([meta["voices"].index(v)], np.int64), "method": np.array([meta["methods"].index(a.method)], np.int64)})[0][0]
        sf.write(f"{d}/{s}.wav", y, meta["sample_rate"]); rows.append({"row": f"tiny_{a.tag}_{a.lens}_{v}", "sid": s, "path": f"{d}/{s}.wav"})
out = f"{D2}/speaker_r4/clips_{a.tag}_{a.lens}.jsonl"
with open(out, "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print(out, len(rows))

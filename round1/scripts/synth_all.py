"""Synthesize 47 sounds (one phoneme each) at ls 1.0 and a per-class length scale, plus 10 words, for every ONNX of a run.
usage (.venv-a): synth_all.py NAME [base]   ('base' = the untuned alba voice, name 'untuned')
Per-class scale = class target mid-length / median natural length (ls 1.0) of that class, clipped to 0.6-3.5."""
import json, os, sys, csv, numpy as np, onnxruntime as ort, soundfile as sf, glob
R = os.path.expanduser("~/kamal/phonics-model"); D = f"{R}/round1"
NAME = sys.argv[1]
ids = json.load(open(f"{D}/scripts/ids.json")); words = json.load(open(f"{D}/data/words_ids.json"))
inv = {r["sid"]: r for r in csv.DictReader(open(f"{R}/inventory/en.tsv"), delimiter="\t")}
def tmid(c):
    a, b = [int(x) for x in inv[c]["target_ms"].split("-")]; return (a + b) / 2000
if NAME == "untuned":
    models = {"untuned": f"{R}/voices/en/en_GB/alba/medium/en_GB-alba-medium.onnx"}
else:
    models = {os.path.basename(p)[:-5]: p for p in sorted(glob.glob(f"{D}/exports/{NAME}/step*.onnx"))}
def run(sess, i, ls, seed=0):
    np.random.seed(seed)
    return sess.run(None, {"input": np.array([i], dtype=np.int64), "input_lengths": np.array([len(i)], dtype=np.int64),
                           "scales": np.array([0.667, ls, 0.8], dtype=np.float32)})[0].squeeze().astype(np.float32)
for tag, path in models.items():
    out = f"{D}/synth/{NAME}/{tag}"; os.makedirs(out + "/ls1.0", exist_ok=True); os.makedirs(out + "/tgt", exist_ok=True); os.makedirs(out + "/words", exist_ok=True)
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"]); res = {}
    d1 = {}
    for sid, i in ids.items():
        y = run(s, i, 1.0); d1[sid] = len(y) / 22050; sf.write(f"{out}/ls1.0/{sid}_ls1.0.wav", y, 22050)
    cls = {}
    for sid in ids: cls.setdefault(inv[sid]["class"], []).append(sid)
    scale = {c: float(np.clip(tmid(v[0]) / np.median([d1[x] for x in v]), 0.6, 3.5)) for c, v in cls.items()}
    for sid, i in ids.items():
        c = inv[sid]["class"]; y = run(s, i, scale[c]); sf.write(f"{out}/tgt/{sid}_tgt.wav", y, 22050)
        res[sid] = {"class": c, "dur_1.0": round(d1[sid], 3), "peak_1.0": round(float(np.abs(sf.read(f"{out}/ls1.0/{sid}_ls1.0.wav")[0]).max()), 3),
                    "scale": round(scale[c], 2), "dur_tgt": round(len(y) / 22050, 3), "peak_tgt": round(float(np.abs(y).max()), 3)}
    for w, v in words.items():
        y = run(s, v["ids"], 1.0); sf.write(f"{out}/words/{w}.wav", y, 22050); res["word:" + w] = {"dur": round(len(y) / 22050, 3), "peak": round(float(np.abs(y).max()), 3)}
    json.dump({"scales": scale, "rows": res}, open(f"{out}/synth.json", "w"), indent=1)
    print(tag, "scales", {k: round(v, 2) for k, v in scale.items()}, flush=True)

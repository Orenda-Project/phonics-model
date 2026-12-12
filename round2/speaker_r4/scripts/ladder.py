"""Diagnosis ladder for stops (run on spark, .venv-a, cwd = round2/speaker_tiny).
For every training clip of a stop (Alice, Seed-VC) make three wavs:  conv (the clip itself, the training target),
copy (its mel + pitch through the r3 vocoder, no acoustic model), tiny (r3 acoustic+vocoder from sound/voice/length only, same length).
Also the real approved clips (website round 1, teacher takes) as they are. Writes diag/<row>/ wavs and diag/clips.jsonl for score_clips.py."""
import os, sys, json, numpy as np, soundfile as sf, torch, onnxruntime as ort
sys.path.insert(0, "."); from common import *; from vocf0 import VocoderF0, f0_track
R = os.path.expanduser("~/kamal/phonics-model"); D2 = f"{R}/round2"; OUT = f"{D2}/speaker_r4/diag"
STOPS = ["stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"]
roles = {k: v["role"] for k, v in json.load(open(f"{D2}/listener/splits.json"))["items"].items()}
man = [json.loads(l) for l in open(f"{D2}/data/manifest.jsonl")]
meta = json.load(open("export/final3/tiny_speaker_meta.json")); ts = ort.InferenceSession("export/final3/tiny_speaker_fp32.onnx", providers=["CPUExecutionProvider"])
dev = "cuda"; voc = VocoderF0(harm=True).to(dev); voc.load_state_dict(torch.load("ck/vocH4.pt", map_location=dev)["voc"]); voc.eval(); mfe = MelFE().to(dev)
clips = []
def put(row, name, sid, y):
    d = f"{OUT}/{row}"; os.makedirs(d, exist_ok=True); sf.write(f"{d}/{name}.wav", y, SR); clips.append({"row": row, "sid": sid, "path": f"{d}/{name}.wav"})
def rd(p):
    y, sr = sf.read(p, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    if sr != SR:
        import librosa; y = librosa.resample(y, orig_sr=sr, target_sr=SR)
    return y
for r in man:
    if r["sid"] not in STOPS: continue
    if r["kind"] == "real":
        sp = r["voice"]; row = "real_web" if sp.startswith("wh_") else ("real_teacher" if sp == "rd_t001" else "real_course")
        if roles.get(r["id"]) == "T1": continue     # T1 is the reference row inside score_clips
        put(row, os.path.basename(r["id"]), r["sid"], rd(f"{D2}/data/{r['path']}"))
    elif r["voice"] == "alice" and r["method"] in ("seedvc", "seedvc_f0") and roles.get(r["id"]) == "train":
        y = pad256(rd(f"{D2}/data/{r['path']}")); name = r["id"].replace("/", "_")
        put("conv", name, r["sid"], y)
        mel = mfe(torch.tensor(y)[None].to(dev)); f0 = f0_track(y, mel.shape[2])[None].to(dev)
        with torch.no_grad(): w = fit(voc(mel, f0), len(y))[0].cpu().numpy()
        put("copy", name, r["sid"], w)
        fr = 1 + len(y) // HOP
        w = ts.run(None, {"sound_ids": np.array([[meta["sounds"].index(r["sid"])]], np.int64), "frames": np.array([[fr]], np.int64), "voice": np.array([meta["voices"].index("alice")], np.int64), "method": np.array([meta["methods"].index("seedvc")], np.int64)})[0][0]
        put("tiny_same", name, r["sid"], w)
with open(f"{OUT}/clips.jsonl", "w") as f:
    for c in clips: f.write(json.dumps(c) + "\n")
import collections; print(collections.Counter(c["row"] for c in clips))

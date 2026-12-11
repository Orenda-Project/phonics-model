"""10 ordinary words through a Piper ONNX, Whisper base transcript (report only; weak judge). venv-a.
usage: words2.py ONNX NAME   (default scales 0.667/1.0/0.8 and calm 0.3/1.0/0.3; also base voice and round-1 for reference when NAME=ref)"""
import sys, os, json, whisper, librosa, numpy as np, onnxruntime as ort, soundfile as sf
R = os.path.expanduser("~/kamal/phonics-model"); SP = f"{R}/round2/speaker_piper"
words = json.load(open(f"{R}/round1/data/words_ids.json"))
m = whisper.load_model("base", device="cpu", download_root=f"{R}/whisper-cache")
onnx, name = sys.argv[1:3]; s = ort.InferenceSession(onnx, providers=["CPUExecutionProvider"]); sr = json.load(open(onnx + ".json"))["audio"]["sample_rate"]
os.makedirs(f"{SP}/out/{name}/words", exist_ok=True); out = {}
for tag, sc in (("def", (0.667, 1.0, 0.8)), ("calm", (0.3, 1.0, 0.3))):
    res = {}
    for w, v in words.items():
        np.random.seed(0)
        y = s.run(None, {"input": np.array([v["ids"]], dtype=np.int64), "input_lengths": np.array([len(v["ids"])], dtype=np.int64), "scales": np.array(sc, dtype=np.float32)})[0].squeeze()
        sf.write(f"{SP}/out/{name}/words/{w}_{tag}.wav", y, sr)
        z = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=16000); z = z / (np.abs(z).max() + 1e-9) * 0.9
        res[w] = m.transcribe(np.pad(z, (0, max(0, 16000 - len(z)))), language="en", fp16=False, temperature=0.0, condition_on_previous_text=False)["text"].strip()
    hit = sum(1 for w, t in res.items() if w in t.lower()); out[tag] = {"hit": hit, "res": res}; print(name, tag, f"{hit}/10", res, flush=True)
json.dump(out, open(f"{SP}/out/{name}/words.json", "w"), indent=1)

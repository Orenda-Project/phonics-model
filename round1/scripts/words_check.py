"""Whisper base transcript of the 10 ordinary words per set (report only; Whisper is a weak judge). .venv-a"""
import sys, os, json, whisper, librosa, numpy as np
R = os.path.expanduser("~/kamal/phonics-model"); D = f"{R}/round1/synth"
m = whisper.load_model("base", device="cpu", download_root=f"{R}/whisper-cache")
sets = sys.argv[1:]; out = {}
for s in sets:
    d = f"{D}/{s}/words"; res = {}
    for f in sorted(os.listdir(d)):
        y, _ = librosa.load(f"{d}/{f}", sr=16000); y = y / (np.abs(y).max() + 1e-9) * 0.9
        res[f[:-4]] = m.transcribe(np.pad(y, (0, max(0, 16000 - len(y)))), language="en", fp16=False, temperature=0.0, condition_on_previous_text=False)["text"].strip()
    out[s] = res; hit = sum(1 for w, t in res.items() if w in t.lower()); print(s, f"{hit}/10 heard as the word", res, flush=True)
json.dump(out, open(f"{R}/round1/scores/words_whisper.json", "w"), indent=1)

"""Whisper base transcript of the 20 words/blends in OUTDIR/words/*.wav (venv-a; weak judge, report only). usage: words10.py OUTDIR"""
import sys, os, glob, json, whisper, librosa, numpy as np, soundfile as sf
R = os.path.expanduser("~/kamal/phonics-model"); O = sys.argv[1]
m = whisper.load_model("base", device="cpu", download_root=f"{R}/whisper-cache"); res = {}
for p in sorted(glob.glob(f"{O}/words/*.wav")):
    w = os.path.basename(p)[:-4]; y, sr = sf.read(p, dtype="float32"); z = librosa.resample(y, orig_sr=sr, target_sr=16000); z = z / (np.abs(z).max() + 1e-9) * 0.9
    res[w] = m.transcribe(np.pad(z, (0, max(0, 16000 - len(z)))), language="en", fp16=False, temperature=0.0, condition_on_previous_text=False)["text"].strip()
hit = sum(1 for w, t in res.items() if w in t.lower()); json.dump(res, open(f"{O}/whisper_words.json", "w")); print(f"whisper words hit {hit}/{len(res)}")

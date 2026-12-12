"""NNCES children (CC0, Telugu-L1 English, 50 children aged 8-12): the Kaggle copy has NO transcripts, so transcribe with a local ASR (openai-whisper small.en, cached).
   Output: nnces_asr.jsonl  {rel, spk, age, kind, text, lp, nsp}.   python -I nnces_asr.py   (venv .venv-a, GPU)"""
import os, sys, json, glob, numpy as np, soundfile as sf, scipy.signal as ss
import whisper, torch
KM = os.path.expanduser("~/kamal/phonics-model"); ROOT = KM + "/data/kaggle/nonnative-children-english-speech-nnces-corpus"; OUT = KM + "/round2/listener_v7/work"; os.makedirs(OUT, exist_ok=True)
m = whisper.load_model("small.en", device="cuda", download_root=KM + "/whisper-cache")
files = sorted(glob.glob(ROOT + "/*/*/*/*/*/*/*.wav")); print(len(files), "files", flush=True)
fo = OUT + "/nnces_asr.jsonl"; done = {json.loads(l)["rel"] for l in open(fo)} if os.path.exists(fo) else set(); f = open(fo, "a")
for n, p in enumerate(files):
    rel = os.path.relpath(p, ROOT)
    if rel in done: continue
    a, sr = sf.read(p, dtype="float32", always_2d=True); a = a.mean(1)
    a = ss.resample_poly(a, 16000, sr).astype(np.float32) if sr != 16000 else a
    r = m.transcribe(a, language="en", temperature=0.0, condition_on_previous_text=False, fp16=True, verbose=None)
    segs = r["segments"]; text = r["text"].strip()
    parts = rel.split("/"); kind = parts[0].split("_")[0]; spk = parts[4]    # Read_Speech_Data/Read_Speech_Data/9Y/Boys_9/M6/M6_04/M6_04_02.wav
    f.write(json.dumps(dict(rel=rel, spk=spk, age=int(parts[2][:-1]), kind=kind, text=text, lp=float(np.mean([x["avg_logprob"] for x in segs])) if segs else -9, nsp=float(np.max([x["no_speech_prob"] for x in segs])) if segs else 1, dur=len(a) / 16000)) + "\n"); f.flush()
    if n % 200 == 0: print(n, text[:80], flush=True)
print("DONE")

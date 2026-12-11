"""Sanity: envelope correlation between source and cropped converted clip (alignment check) and tail energy. .venv-a"""
import json, numpy as np, soundfile as sf, librosa, os
D = os.path.expanduser("~/kamal/phonics-model/round1/data")
env = lambda y: np.sqrt(np.convolve(y**2, np.ones(441)/441, "same"))[::220]
cc = []; tail = []
for x in map(json.loads, open(f"{D}/train_src.jsonl")):
    s, _ = librosa.load(x["path"], sr=22050); c, _ = sf.read(f"{D}/wavs_A/{x['id']}.wav")
    a, b = env(s), env(c); n = min(len(a), len(b)); cc.append(np.corrcoef(a[:n], b[:n])[0, 1])
    tail.append(float(np.abs(c[-int(.03*22050):]).max()))
print("env corr mean", round(float(np.nanmean(cc)), 3), "p10", round(float(np.nanpercentile(cc, 10)), 3), "min", round(float(np.nanmin(cc)), 3), "n<0.5:", int(np.sum(np.array(cc) < 0.5)))
print("tail(last 30ms) peak mean", round(float(np.mean(tail)), 3))

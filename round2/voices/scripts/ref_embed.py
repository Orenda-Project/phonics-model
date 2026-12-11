"""Embed candidate references (wavlm-base-plus-sv x-vector), median F0, HNR; write refs/cand_stats.json. Run: ~/kamal/phonics-model/.venv-a/bin/python"""
import os, glob, json, numpy as np, librosa, torch, parselmouth
os.environ["HF_HUB_OFFLINE"] = "1"
V = os.path.expanduser("~/kamal/phonics-model/round2/voices")
from transformers import AutoFeatureExtractor, WavLMForXVector
fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv", cache_dir=os.path.expanduser("~/.cache/huggingface/hub"))
m = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv", cache_dir=os.path.expanduser("~/.cache/huggingface/hub")).cuda().eval()
res = {}
for f in sorted(glob.glob(V + "/refs/cand/*.wav")):
    n = os.path.basename(f)[:-4]
    y, _ = librosa.load(f, sr=16000, mono=True)
    x = fe(y, sampling_rate=16000, return_tensors="pt")
    with torch.no_grad(): e = torch.nn.functional.normalize(m(input_values=x["input_values"].cuda()).embeddings[0], dim=-1).cpu().numpy()
    snd = parselmouth.Sound(y.astype(np.float64), 16000)
    pit = snd.to_pitch_ac(pitch_floor=60, pitch_ceiling=500); f0 = pit.selected_array["frequency"]; f0 = f0[f0 > 0]
    h = snd.to_harmonicity_cc(); hv = h.values[h.values > -200]
    res[n] = {"emb": e.tolist(), "f0": float(np.median(f0)), "hnr": float(np.median(hv)), "dur": len(y) / 16000}
json.dump(res, open(V + "/refs/cand_stats.json", "w"))
names = list(res); E = np.array([res[n]["emb"] for n in names])
D = 1 - E @ E.T
print("name f0 hnr dur | nearest(dist)")
for i, n in enumerate(names):
    j = np.argsort(D[i])[1]
    print(f"{n:38s} {res[n]['f0']:5.0f} {res[n]['hnr']:5.1f} {res[n]['dur']:5.1f} | {names[j]} {D[i][j]:.2f}")

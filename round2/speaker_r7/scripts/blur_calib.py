"""Calibrate a mel 'blur' augmentation so real mels look like the acoustic model's predicted mels: per-band time std 0.78x and second-difference roughness 0.43x of the target (r6 mel_flat_check).
 python -I blur_calib.py     (spark .venv-a)   prints ratios for temporal Gaussian smoothing sigma (frames) x frequency sigma (bins)"""
import os, sys, pickle, numpy as np, torch
from scipy.ndimage import gaussian_filter1d
R = os.path.expanduser("~/kamal/phonics-model"); ST = f"{R}/round2/speaker_tiny"; sys.path.insert(0, ST); from common import MelFE, pad256
d = pickle.load(open(f"{ST}/data/items8.pkl", "rb")); its = [i for i in d["items"] if i["split"] == "train" and i["coll"] != "readingcraft"]; rng = np.random.default_rng(0); sel = rng.choice(len(its), 300, replace=False)
mfe = MelFE().cuda(); M = []
for i in sel:
    y = pad256(its[i]["wav"]); M.append(mfe(torch.tensor(y)[None].cuda())[0].cpu().numpy())
def stats(m):
    lev = np.log(np.exp(m).sum(0) + 1e-9); act = lev > lev.max() - 3.45; a = m[:, act]
    if a.shape[1] < 6: return None
    return a.std(1).mean(), np.abs(np.diff(a, 2, axis=1)).mean()
base = [stats(m) for m in M]
print("sigma_t sigma_f | std ratio | roughness ratio")
for st in (0, 0.5, 0.75, 1.0, 1.5, 2.0):
    for sf in (0, 1.0, 2.0):
        r = []
        for m, b in zip(M, base):
            if b is None: continue
            x = gaussian_filter1d(m, st, axis=1, mode="nearest") if st > 0 else m; x = gaussian_filter1d(x, sf, axis=0, mode="nearest") if sf > 0 else x
            s = stats(x); 
            if s: r.append((s[0] / b[0], s[1] / b[1]))
        r = np.array(r).mean(0); print(f"{st:5.2f} {sf:5.1f} | {r[0]:.2f} | {r[1]:.2f}")

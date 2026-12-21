"""Gauntlet F (res/bake5): naturalness. UTMOS (utmos22_strong via SpeechMOS torch.hub cache) + spectral-flatness buzz measure + human bar clips.
Run with ~/kamal/sound-garden-listen/venv/bin/python -I. Writes only under res/bake5/."""
import os, sys, json, glob
import numpy as np
R = os.path.expanduser("~/kamal/phonics-model"); S = f"{R}/round2/speaker_r10"; B5 = f"{S}/res/bake5"; B3 = f"{S}/res/bake3"
os.environ["HF_HUB_OFFLINE"] = "1"
LIVE = f"{S}/res/bake/Yg9_250fix_p228"
class MOS:
    def __init__(self, threads=2):
        import torch, librosa
        torch.set_num_threads(threads); self.torch = torch; self.librosa = librosa
        self.m = torch.hub.load(os.path.expanduser("~/.cache/torch/hub/tarepan_SpeechMOS_v1.2.0"), "utmos22_strong", source="local", trust_repo=True).eval()
    def score(self, y, sr):
        y = y.astype("float32")
        if sr != 16000: y = self.librosa.resample(y, orig_sr=sr, target_sr=16000)
        y = y / (np.abs(y).max() + 1e-9) * 0.9
        # pad 0.2 s of silence each side so very short clips are not cut by the feature extractor
        y = np.concatenate([np.zeros(3200, "float32"), y, np.zeros(3200, "float32")])
        with self.torch.no_grad(): return float(self.m(self.torch.from_numpy(y)[None], 16000)[0])
def flatness(y, sr):
    """buzz measure: mean spectral flatness over voiced frames (higher = noisier/buzzier) and the spectral-flux variance (lower = flat, monotone)."""
    import librosa
    y = y / (np.abs(y).max() + 1e-9); a = np.where(np.abs(y) > 0.02)[0]
    if len(a) < 400: return {"sf": None, "flux": None}
    y = y[a[0]:a[-1] + 1]; S_ = np.abs(librosa.stft(y, n_fft=512, hop_length=128)) + 1e-9
    sf_ = librosa.feature.spectral_flatness(S=S_)[0]; e = S_.sum(0); v = e > 0.1 * e.max()
    fl = np.sqrt((np.diff(np.log(S_), axis=1) ** 2).mean(0)) if S_.shape[1] > 2 else np.zeros(1)
    return {"sf": float(sf_[v].mean()) if v.any() else None, "flux": float(fl.mean())}
def load(f):
    import soundfile as sf
    y, sr = sf.read(f, dtype="float32"); return (y.mean(1) if y.ndim > 1 else y), sr

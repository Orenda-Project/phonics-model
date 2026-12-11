"""Cache LibriTTS (CC BY 4.0) dev-clean + test-clean as one int16 array at 22.05 kHz, for vocoder pretraining."""
import sys, glob, numpy as np, soundfile as sf, librosa
from concurrent.futures import ProcessPoolExecutor
def load(p):
    y, sr = sf.read(p, dtype="float32")
    if y.ndim > 1: y = y.mean(1)
    y = librosa.resample(y, orig_sr=sr, target_sr=22050)
    return (np.clip(y, -1, 1) * 32767).astype(np.int16)
if __name__ == "__main__":
    fs = sorted(glob.glob("libri/**/*.wav", recursive=True))
    print(len(fs), "files", flush=True)
    with ProcessPoolExecutor(12) as ex: ys = list(ex.map(load, fs, chunksize=16))
    off = np.cumsum([0] + [len(y) for y in ys])
    np.save("data/libri_pcm.npy", np.concatenate(ys)); np.save("data/libri_off.npy", off)
    print("hours", off[-1] / 22050 / 3600)

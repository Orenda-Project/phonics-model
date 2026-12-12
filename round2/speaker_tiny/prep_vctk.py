"""Round 4: clean open studio speech for the vocoder. VCTK (CC BY 4.0), 22 kHz mirror HF arampacha/vctk_22kHz raw_data.zip, read with HTTP range requests.
Takes NSPK speakers x NUTT utterances, trims silence (top_db 35, 40 ms margin), writes data/vctk_pcm.npy (int16 22.05k), vctk_off.npy, vctk_f0.npy, vctk_f0_off.npy (same format as the libri files).
usage: python prep_vctk.py 60 45"""
import os, sys, io, numpy as np, soundfile as sf, librosa
sys.path.insert(0, os.path.expanduser("~/kamal/phonics-model/vcreview/pylib"))
from remotezip import RemoteZip
from concurrent.futures import ThreadPoolExecutor
NSPK, NUTT = int(sys.argv[1]), int(sys.argv[2])
z = RemoteZip("https://huggingface.co/datasets/arampacha/vctk_22kHz/resolve/main/raw_data.zip")
names = sorted(n for n in z.namelist() if n.endswith(".wav"))
spk = sorted({n.split("/")[-2] if "/" in n else n[:4] for n in names}); print(len(names), "files", len(spk), "speakers", names[:2], flush=True)
rng = np.random.default_rng(0); pick = list(rng.choice(spk, min(NSPK, len(spk)), replace=False)); sel = []
for s in pick:
    f = [n for n in names if f"/{s}/" in n or n.startswith(s + "/")]; f = [x for x in f if int(x.split("_")[-1][:3]) >= 3]; sel += f[:NUTT]
print(len(sel), "selected", flush=True)
import threading
TL = threading.local()
def get(n):
    try:
        if not hasattr(TL, "z"): TL.z = RemoteZip("https://huggingface.co/datasets/arampacha/vctk_22kHz/resolve/main/raw_data.zip")
        zz = TL.z
        y, sr = sf.read(io.BytesIO(zz.read(n)), dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
        if sr != 22050: y = librosa.resample(y, orig_sr=sr, target_sr=22050)
        _, ix = librosa.effects.trim(y, top_db=35); m = int(0.04 * 22050); y = y[max(0, ix[0] - m):ix[1] + m]
        return (np.clip(y, -1, 1) * 32767).astype(np.int16) if len(y) > 22050 * 0.8 else None
    except Exception as e: return None
with ThreadPoolExecutor(8) as ex: ys = [y for y in ex.map(get, sel) if y is not None]
off = np.cumsum([0] + [len(y) for y in ys]); np.save("data/vctk_pcm.npy", np.concatenate(ys)); np.save("data/vctk_off.npy", off); print("hours", off[-1] / 22050 / 3600, "clips", len(ys), flush=True)
from vocf0 import f0_track
from concurrent.futures import ProcessPoolExecutor
def work(i):
    y = ys[i].astype(np.float32) / 32768; y = np.pad(y, (0, (-len(y)) % 256)); return f0_track(y, 1 + len(y) // 256).numpy().astype(np.float16)
with ProcessPoolExecutor(14) as ex: res = list(ex.map(work, range(len(ys)), chunksize=8))
foff = np.cumsum([0] + [r.shape[1] for r in res]); np.save("data/vctk_f0.npy", np.concatenate(res, 1)); np.save("data/vctk_f0_off.npy", foff); print("done", foff[-1])

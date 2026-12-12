"""Round 5 vocoder data: more clean open studio speech.
 python prep_data_r5.py vctk 109 100   -> data/vctk2_*  (VCTK CC BY 4.0, all speakers of the 22 kHz mirror, 100 utts each, silence trimmed)
 python prep_data_r5.py hifi 0003 0011 ... -> data/hifi_*  (Hi-Fi TTS clean, CC BY 4.0, LibriVox audiobooks read in studio quality, 44.1 kHz -> 22.05 kHz)
Output format = same as round 4 (int16 pcm concat, offsets, f0 track (2,F) per clip)."""
import os, sys, io, numpy as np, soundfile as sf, librosa
R = os.path.expanduser("~/kamal/phonics-model"); H = f"{R}/round2/speaker_r5"; ST = f"{R}/round2/speaker_tiny"
sys.path.insert(0, f"{H}/pylib"); sys.path.insert(0, f"{R}/vcreview/pylib"); sys.path.insert(0, ST)
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
SR = 22050


def trim(y):
    _, ix = librosa.effects.trim(y, top_db=35); m = int(0.04 * SR); return y[max(0, ix[0] - m):ix[1] + m]


YS = None
def _work(i):
    from vocf0 import f0_track
    y = YS[i].astype(np.float32) / 32768; y = np.pad(y, (0, (-len(y)) % 256)); return f0_track(y, 1 + len(y) // 256).numpy().astype(np.float16)


def f0_only(name):
    global YS
    pcm = np.load(f"{H}/data/{name}_pcm.npy", mmap_mode="r"); off = np.load(f"{H}/data/{name}_off.npy"); YS = [np.asarray(pcm[off[i]:off[i + 1]]) for i in range(len(off) - 1)]
    with ProcessPoolExecutor(12) as ex: res = list(ex.map(_work, range(len(YS)), chunksize=8))
    foff = np.cumsum([0] + [r.shape[1] for r in res]); np.save(f"{H}/data/{name}_f0.npy", np.concatenate(res, 1)); np.save(f"{H}/data/{name}_f0_off.npy", foff); print("f0 done", foff[-1], flush=True)


def finish(ys, name):
    off = np.cumsum([0] + [len(y) for y in ys]); np.save(f"{H}/data/{name}_pcm.npy", np.concatenate(ys)); np.save(f"{H}/data/{name}_off.npy", off)
    print(name, "hours", off[-1] / SR / 3600, "clips", len(ys), flush=True)
    f0_only(name)


def vctk(nspk, nutt):
    from remotezip import RemoteZip
    U = "https://huggingface.co/datasets/arampacha/vctk_22kHz/resolve/main/raw_data.zip"
    z = RemoteZip(U); names = sorted(n for n in z.namelist() if n.endswith(".wav"))
    spk = sorted({n.split("/")[-2] if "/" in n else n[:4] for n in names}); print(len(names), "files", len(spk), "speakers", flush=True)
    sel = []
    for s in spk[:nspk]:
        f = [n for n in names if f"/{s}/" in n or n.startswith(s + "/")]; f = [x for x in f if int(x.split("_")[-1][:3]) >= 3]; sel += f[:nutt]
    import threading; TL = threading.local()
    def get(n):
        try:
            if not hasattr(TL, "z"): TL.z = RemoteZip(U)
            y, sr = sf.read(io.BytesIO(TL.z.read(n)), dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
            if sr != SR: y = librosa.resample(y, orig_sr=sr, target_sr=SR)
            y = trim(y); return (np.clip(y, -1, 1) * 32767).astype(np.int16) if len(y) > SR * 0.8 else None
        except Exception: return None
    with ThreadPoolExecutor(8) as ex: ys = [y for y in ex.map(get, sel) if y is not None]
    finish(ys, "vctk2")


def hifi(shards, per=1200):
    import pyarrow.parquet as pq, subprocess
    rng = np.random.default_rng(0); ys = []
    for sh in shards:
        p = f"{H}/data/hifi_{sh}.parquet"
        if not os.path.exists(p):
            subprocess.run(["curl", "-sL", "-o", p, f"https://huggingface.co/datasets/MikhailT/hifi-tts/resolve/refs%2Fconvert%2Fparquet/clean/train/{sh}.parquet"], check=True)
        t = pq.read_table(p); print(sh, t.num_rows, t.schema.names, flush=True)
        col = [c for c in t.schema.names if "audio" in c][0]; idx = rng.choice(t.num_rows, min(per, t.num_rows), replace=False)
        for i in idx:
            a = t.column(col)[int(i)].as_py()
            try:
                y, sr = sf.read(io.BytesIO(a["bytes"]), dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
                if len(y) > sr * 9: s0 = rng.integers(0, len(y) - sr * 8); y = y[s0:s0 + sr * 8]
                y = librosa.resample(y, orig_sr=sr, target_sr=SR); y = trim(y)
                if len(y) > SR * 0.8: ys.append((np.clip(y, -1, 1) * 32767).astype(np.int16))
            except Exception as e: print("skip", e)
        os.remove(p)
    finish(ys, "hifi")


if __name__ == "__main__":
    if sys.argv[1] == "f0": f0_only(sys.argv[2])
    elif sys.argv[1] == "vctk": vctk(int(sys.argv[2]), int(sys.argv[3]))
    else: hifi(sys.argv[2:])

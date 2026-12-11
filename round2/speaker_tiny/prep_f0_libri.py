import numpy as np, sys
from concurrent.futures import ProcessPoolExecutor
from vocf0 import f0_track
pcm = np.load("data/libri_pcm.npy", mmap_mode="r"); off = np.load("data/libri_off.npy")
def work(rng):
    outs = []
    for i in range(*rng):
        y = np.asarray(pcm[off[i]:off[i + 1]], dtype=np.float32) / 32768
        F = 1 + len(y) // 256
        outs.append(f0_track(np.pad(y, (0, (-len(y)) % 256)), F).numpy().astype(np.float16))
    return outs
if __name__ == "__main__":
    n = len(off) - 1; chunks = [(a, min(n, a + 60)) for a in range(0, n, 60)]
    with ProcessPoolExecutor(14) as ex: res = [o for r in ex.map(work, chunks) for o in r]
    foff = np.cumsum([0] + [r.shape[1] for r in res]); np.save("data/libri_f0.npy", np.concatenate(res, 1)); np.save("data/libri_f0_off.npy", foff); print("done", foff[-1])

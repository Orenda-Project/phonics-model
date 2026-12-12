"""spectrogram grid: rows = clip sources, columns = sounds. usage: specgrid.py out.png sid1,sid2 name=jsonl [name=jsonl ...]  (jsonl = clips list with row,sid,path; first clip per sid)"""
import sys, json, numpy as np, soundfile as sf, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, librosa
out = sys.argv[1]; sids = sys.argv[2].split(","); srcs = [a.split("=") for a in sys.argv[3:]]
fig, ax = plt.subplots(len(srcs), len(sids), figsize=(4 * len(sids), 2.2 * len(srcs)), squeeze=False)
for i, (nm, f) in enumerate(srcs):
    rows = [json.loads(l) for l in open(f)]
    for j, s in enumerate(sids):
        r = next((x for x in rows if x["sid"] == s), None); a = ax[i][j]; a.set_xticks([]); a.set_yticks([])
        if i == 0: a.set_title(s)
        if j == 0: a.set_ylabel(nm, fontsize=7)
        if not r: continue
        y, sr = sf.read(r["path"], dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
        S = librosa.amplitude_to_db(np.abs(librosa.stft(y / (np.abs(y).max() + 1e-9), n_fft=1024, hop_length=128)), ref=1.0)
        a.imshow(S, origin="lower", aspect="auto", vmin=-90, vmax=0, cmap="magma")
plt.tight_layout(); plt.savefig(out, dpi=70)

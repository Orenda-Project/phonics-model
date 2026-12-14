"""Audit of the training targets for the always-wrong sounds (spark .venv-a, CPU). For each focus sound, per collection and kind (real / converted): clip count, median duration, voiced share, share of power above 3 kHz / 6 kHz (active frames),
so we can see whether the targets look like the real references (teacher takes, ReadingCraft, Kaggle, Chaski).  python -I audit_targets9.py > res/audit_targets9.md"""
import os, sys, pickle, json, collections, numpy as np, librosa, soundfile as sf
R = os.path.expanduser("~/kamal/phonics-model/round2"); sys.path.insert(0, f"{R}/speaker_tiny"); sys.path.append(f"{R}/speaker_r4/pylib_mpl")
from vocf0 import f0_track
FOCUS = ["stop-g", "digraph-zh", "digraph-ng", "cons-v", "cons-l", "digraph-th-quiet"]
d = pickle.load(open(f"{R}/speaker_tiny/data/items8.pkl", "rb")); K = pickle.load(open(f"{R}/speaker_r8/ck/items_kaggle.pkl", "rb"))
def stats(y):
    y = np.asarray(y, np.float32); S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256)) ** 2; e = S.sum(0); a = e > e.max() * 1e-3
    f = np.fft.rfftfreq(1024, 1 / 22050); Pw = S[:, a].sum(1); ft = f0_track(y, S.shape[1]); v = ft[1].numpy()[a].mean() if a.any() else 0
    return len(y) / 22050, float(v), float(Pw[f >= 3000].sum() / Pw.sum()), float(Pw[f >= 6000].sum() / Pw.sum())
rows = collections.defaultdict(list)
for it in d["items"] + K:
    if it["sid"] in FOCUS and it.get("split", "train") in ("train", "val", "take", "pair"):
        rows[(it["sid"], it["coll"], it["kind"], it["split"] if "split" in it else "train")].append(it)
print("| sound | collection | kind | split | n | dur s (median) | voiced share | >3 kHz % | >6 kHz % |\n|---|---|---|---|---|---|---|---|---|")
for k in sorted(rows):
    L = rows[k][:40]; S = np.array([stats(i["wav"]) for i in L])
    print(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {len(rows[k])} | {np.median(S[:,0]):.2f} | {np.median(S[:,1]):.2f} | {100*np.median(S[:,2]):.1f} | {100*np.median(S[:,3]):.1f} |")
# references for the same sounds: teacher takes / ReadingCraft first takes used on the pages
for st in ("real_human", "real_rc"):
    for r in map(json.loads, open(f"{R}/speaker_r9/res/clips_{st}.jsonl")):
        if r["sid"] in FOCUS:
            y, sr = sf.read(r["path"], dtype="float32"); y = y.mean(1) if y.ndim > 1 else y; y = librosa.resample(y, orig_sr=sr, target_sr=22050) if sr != 22050 else y; s = stats(y)
            print(f"| {r['sid']} | REFERENCE {st} | page clip | - | 1 | {s[0]:.2f} | {s[1]:.2f} | {100*s[2]:.1f} | {100*s[3]:.1f} |")

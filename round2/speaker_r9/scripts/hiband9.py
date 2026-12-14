"""Share of spectral power above 3 kHz and above 6 kHz (of the whole clip, 1024-pt STFT, active frames within 30 dB of the peak frame) per clip set and sound class. CPU only, MACHINE measure.
 python -I hiband8.py set1 set2 ...   (res/clips_<set>.jsonl) -> markdown, median of the per-clip shares in dB-free percent"""
import json, os, sys, numpy as np, soundfile as sf, librosa
H = os.path.expanduser("~/kamal/phonics-model/round2/speaker_r9/res")
CL = {"fricatives": {"cons-f", "cons-s", "digraph-sh", "digraph-th-quiet", "cons-h"}, "voiced fricatives": {"cons-v", "cons-z", "digraph-th-voiced", "digraph-zh"}, "stops+ch": {"stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"},
      "nasals/liquids/glides": {"cons-m", "cons-n", "digraph-ng", "cons-l", "cons-r", "cons-w", "cons-y", "extra-qu", "extra-x"}}
def cls(s): return next((k for k, v in CL.items() if s in v), "vowels")
def share(p):
    y, sr = sf.read(p, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    if sr != 22050: y = librosa.resample(y, orig_sr=sr, target_sr=22050)
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256)) ** 2; e = S.sum(0); a = e > e.max() * 1e-3
    if a.sum() < 2: return None
    f = np.fft.rfftfreq(1024, 1 / 22050); P = S[:, a].sum(1); return P[f >= 3000].sum() / P.sum(), P[f >= 6000].sum() / P.sum()
print("| set | " + " | ".join(f"{c} >3k / >6k %" for c in list(CL) + ["vowels"]) + " | all >3k / >6k % |\n|---|" + "---|" * 5)
for k in sys.argv[1:]:
    rows = [json.loads(l) for l in open(f"{H}/clips_{k}.jsonl")]; R = {}
    for r in rows:
        v = share(r["path"])
        if v: R.setdefault(cls(r["sid"]), []).append(v); R.setdefault("all", []).append(v)
    print(f"| {k} | " + " | ".join(f"{100*np.median([x[0] for x in R[c]]):.1f} / {100*np.median([x[1] for x in R[c]]):.1f} (n={len(R[c])})" if c in R else "-" for c in list(CL) + ["vowels", "all"]) + " |")

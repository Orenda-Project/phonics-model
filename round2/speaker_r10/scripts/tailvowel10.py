"""Added-vowel detector for held sounds (Kamal 2026-12-16: m="ma", n="na", sh="sha"; critic10 missed all three).
A vowel tail = the end of the clip gets much more 300-3000 Hz energy than its steady middle (nasal murmur and hiss have little there),
and for unvoiced sounds the end turns voiced. Score in dB; higher = more vowel-like tail.
usage (.venv-a): tailvowel10.py DIR [DIR2 ...]   (DIR holds <sid>.wav)  -> prints sid  tail_db  late_voiced per dir"""
import sys, glob, os, numpy as np, soundfile as sf, librosa
HOLD = "cons-m cons-n digraph-ng cons-l cons-r cons-f cons-s digraph-sh digraph-th-quiet cons-v cons-z digraph-zh digraph-th-voiced".split()
UNV = {"cons-f", "cons-s", "digraph-sh", "digraph-th-quiet"}
def tail(p, sid):
    y, sr = sf.read(p, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    y = librosa.resample(y, orig_sr=sr, target_sr=22050) if sr != 22050 else y; sr = 22050
    a = np.where(np.abs(y) > 0.02 * np.abs(y).max())[0]; z = y[a[0]:a[-1] + 1]
    S = np.abs(librosa.stft(z, n_fft=512, hop_length=128)) ** 2; fr = librosa.fft_frequencies(sr=sr, n_fft=512)
    mid_band = S[(fr >= 300) & (fr <= 3000)].sum(0); low = S[fr < 300].sum(0) + 1e-9; hi = S[fr > 3000].sum(0) + 1e-9
    r = 10 * np.log10(mid_band / (low + hi) + 1e-9); n = len(r)
    if n < 8: return None, None
    t = r[int(n * .7):].mean() - r[int(n * .3):int(n * .7)].mean()
    lv = 0.0
    if sid in UNV:
        f0, v, _ = librosa.pyin(z, fmin=70, fmax=400, sr=sr, frame_length=1024, hop_length=256); lv = float(v[int(len(v) * .6):].mean())
    return round(float(t), 1), round(lv, 2)
for D in sys.argv[1:]:
    print("##", D)
    for sid in HOLD:
        p = f"{D}/{sid}.wav"
        if os.path.exists(p): t, lv = tail(p, sid); print(f"{sid:18s} tail_db {t:6} late_voiced {lv}")

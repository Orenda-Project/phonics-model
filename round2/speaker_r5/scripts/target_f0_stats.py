"""F0 wobble (std in cents over voiced 5 ms frames, Praat) of the TRAINING targets by kind/method, vs real clips. spark, cwd speaker_r5"""
import pickle, sys, numpy as np, collections, parselmouth
d = pickle.load(open(sys.argv[1], "rb")); g = collections.defaultdict(list); rng = np.random.default_rng(0)
VOICED = {"short-a","short-e","short-i","short-o","short-u","long-a","long-e","long-i","long-o","long-oo","short-oo","cons-m","cons-n","cons-l","cons-r","r-ar","r-or","r-er","schwa","oi-oy","ow-ou","aw-au"}
its = [i for i in d["items"] if i["split"] == "train" and i["sid"] in VOICED]
for i in its:
    s = parselmouth.Sound(i["wav"].astype(np.float64), 22050); f = s.to_pitch_ac(time_step=0.005, pitch_floor=70, pitch_ceiling=500).selected_array["frequency"]; f = f[f > 0]
    if len(f) > 20: g[i["method"] if i["kind"] == "converted" else "REAL"].append(np.std(1200 * np.log2(f / np.median(f))))
for k, v in sorted(g.items()): print(f"{k:14s} n={len(v):4d} median f0 std {np.median(v):6.1f} cents  mean {np.mean(v):6.1f}")

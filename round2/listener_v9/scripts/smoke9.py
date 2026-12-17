import os, sys, collections, numpy as np, torch
V9R = os.path.expanduser("~/kamal/phonics-model/round2/listener_v9"); sys.path.insert(0, os.path.expanduser("~/kamal/phonics-model/round2/listener_v7/scripts")); sys.path.insert(0, V9R + "/scripts")
import ds9
lst = sys.argv[1]; data = sys.argv[2]; packs = ["work/nnces"] + ([] if lst == "clean" else ["work/l2arctic", "work/elit"])
os.chdir(os.path.expanduser("~/kamal/phonics-model/round2/listener_v7"))
mx = ds9.build(data, "", print, packs, lst, 0.15)
print("parts", [len(p) for p in mx.parts], "mix", mx.mix)
rng = np.random.default_rng(0); c = collections.Counter()
for j in range(len(mx.parts)):
    for _ in range(20):
        w, lo, hi, y = mx.parts[j][int(rng.integers(len(mx.parts[j])))]; c[j] += 1
        assert np.isfinite(w.numpy()).all()
print("sampled ok", dict(c))

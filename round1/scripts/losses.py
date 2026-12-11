"""Loss summary per 500-step window + validation points. usage (.venv-piper or .venv-a with tensorboard): losses.py RUN_DIR"""
import sys, glob, numpy as np
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
ea = EventAccumulator(glob.glob(sys.argv[1] + "/lightning_logs/version_0/events*")[0], size_guidance={"scalars": 0}); ea.Reload()
tags = ["loss_g", "loss_d", "train_mel", "train_dur", "train_kl"]; T = ea.Tags()["scalars"]
S = {t: np.array([(x.step, x.value) for x in ea.Scalars(t)]) for t in tags if t in T}
mx = int(max(v[:, 0].max() for v in S.values())); W = 500
print("window  " + "  ".join(f"{t:>9s}" for t in S))
for a in range(0, mx + 1, W):
    print(f"{a:5d}-{a+W:<5d}" + "  ".join(f"{v[(v[:,0]>=a)&(v[:,0]<a+W), 1].mean():9.3f}" if ((v[:,0]>=a)&(v[:,0]<a+W)).any() else " " * 9 for v in S.values()))
for t in ("val_mel", "val_dur", "val_loss", "val_mos"):
    if t in T: print(t, [(x.step, round(x.value, 3)) for x in ea.Scalars(t)])

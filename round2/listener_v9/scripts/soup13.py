"""Weighted weight-average (model soup) of 3mb students. usage: venv/bin/python -I soup13.py NAME m1:w1,m2:w2,...   -> runs/NAME/3mb.pt + step.txt (all members must share the architecture; keys are checked)"""
import os, sys, torch
V9 = os.path.expanduser("~/kamal/phonics-model/round2/listener_v9"); V7 = V9.replace("listener_v9", "listener_v7")
name = sys.argv[1]; mem = [(a.split(":")[0], float(a.split(":")[1])) for a in sys.argv[2].split(",")]; tot = sum(w for _, w in mem)
sds = [torch.load(next(p for p in (f"{V9}/runs/{m}/3mb.pt", f"{V7}/runs/{m}/3mb.pt") if os.path.exists(p)), map_location="cpu") for m, _ in mem]
assert all(list(sd.keys()) == list(sds[0].keys()) and all(sd[k].shape == sds[0][k].shape for k in sd) for sd in sds), "architecture mismatch"
avg = {k: (sum(w * sd[k].float() for (m, w), sd in zip(mem, sds)) / tot).to(sds[0][k].dtype) if sds[0][k].is_floating_point() else sds[0][k] for k in sds[0]}
out = f"{V9}/runs/{name}"; os.makedirs(out, exist_ok=True); torch.save(avg, f"{out}/3mb.pt"); open(f"{out}/step.txt", "w").write("1")
print("soup", name, mem, len(avg), "tensors")

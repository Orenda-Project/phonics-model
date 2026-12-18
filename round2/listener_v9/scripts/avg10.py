"""Averaged-checkpoint stage: mean of the student weights of runs MEMBERS for each size, written to listener_v9/runs/NAME/<size>.pt + step.txt (so queue10 sees the stage as finished and evaluates it like any run).
usage: venv/bin/python -I avg10.py NAME STEPS SIZES M1,M2,M3"""
import os, sys, torch
V9 = os.path.expanduser("~/kamal/phonics-model/round2/listener_v9"); V7 = V9.replace("listener_v9", "listener_v7")
name, steps, sizes, members = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(","), sys.argv[4].split(",")
out = f"{V9}/runs/{name}"; os.makedirs(out, exist_ok=True)
for sz in sizes:
    sds = [torch.load(next(p for p in (f"{V9}/runs/{m}/{sz}.pt", f"{V7}/runs/{m}/{sz}.pt") if os.path.exists(p)), map_location="cpu") for m in members]
    avg = {k: (sum(sd[k].float() for sd in sds) / len(sds)).to(sds[0][k].dtype) if sds[0][k].is_floating_point() else sds[0][k] for k in sds[0]}
    torch.save(avg, f"{out}/{sz}.pt"); print("averaged", sz, members, len(avg), "tensors")
open(f"{out}/step.txt", "w").write(str(steps))

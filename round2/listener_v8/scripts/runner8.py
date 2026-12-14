"""listener v8 big-teacher runner (ON SPARK, detached, resumable: just start it again). Segments of the classifier fine-tune -> verifier on the frozen snapshot -> calibration/eval on the held-out sets -> next segment.
   Phase 1 'T1': 6000 steps bs 32 (segments of 2000). Phase 2 'T2k': extension rounds from the last snapshot (lr 1e-5, 2000 steps each) until the deadline. Never exits on a crash: logs and goes on.
   INTERNAL ONLY (trained on CC BY-NC / licence-doubtful data).   python -I runner8.py"""
import os, sys, json, time, subprocess, datetime, shutil
V8 = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R2 = os.path.dirname(V8); V7 = R2 + "/listener_v7"; os.chdir(V8)
PY = os.path.expanduser("~/kamal/sound-garden-listen/venv/bin/python"); ENV = dict(os.environ, HF_HUB_OFFLINE="1", PCREP="8", LONGP="0.25")
DL = datetime.datetime.fromisoformat("2026-12-15T11:00:00+05:00").timestamp(); STAT = V8 + "/logs/overnight_status.log"; RES = V8 + "/logs/overnight_results.md"; DATA = "hil,r2,r3,chk,pcoll,ln7"
def log(ev, **kv): open(STAT, "a").write(time.strftime("%Y-%m-%d %H:%M:%S") + f" {ev} " + " ".join(f"{k}={v}" for k, v in kv.items()) + "\n")
def avail(): return int(subprocess.check_output("free -g | awk '/^Mem/{print $7}'", shell=True).decode().strip())
def wait_mem():
    while avail() < 40 and time.time() < DL: log("wait_mem", avail_gb=avail()); time.sleep(120)
def run(cmd, out): 
    with open(out, "a") as f: return subprocess.call("nice -n 10 " + cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, env=ENV, cwd=V8)
def last_step(name):
    p = f"{V8}/runs/{name}/ckpt.pt"; 
    try: return int(subprocess.check_output(f"grep -a 'step ' logs/train_{name}.log | grep -a -o '^step [0-9]*' | tail -1 | cut -d' ' -f2", shell=True, cwd=V8).decode().strip() or 0)
    except Exception: return 0
def evaluate(name, tag, step):
    out = f"v8_{name}_{step}"; ck = f"{V8}/runs/{name}/snap_{step}.pt"
    if not os.path.exists(ck): shutil.copy(f"{V8}/runs/{name}/final.pt", ck)
    wait_mem(); log("verify_start", stage=name, step=step)
    rc = run(f"{PY} -I scripts/verify8.py c5_chk --ckpt {ck} --data {DATA} --out {out}", f"logs/verify_{out}.log"); log("verify_end", stage=name, step=step, exit=rc)
    if rc: return
    o = subprocess.run(f"CUDA_VISIBLE_DEVICES= {PY} -I {V7}/scripts/calibrate7.py {out}", shell=True, capture_output=True, text=True, env=ENV).stdout
    keep = "\n".join(l[:600] for l in o.splitlines() if l.startswith(("M3", "top1", "ear M3")))
    open(RES, "a").write(f"\n## {tag} step {step} ({time.strftime('%Y-%m-%d %H:%M')})  teacher={out}\n```\n{keep}\n```\n")
    for f in (f"{V7}/preds/calib_{out}.json", f"{V7}/preds/pairs_{out}.npz"): 
        if os.path.exists(f): shutil.copy(f, f"{V8}/preds/")
    log("eval_done", stage=name, step=step, m3=keep.splitlines()[0][:150] if keep else "none")
def segment(name, total, seg_end, init, lr):
    for attempt in range(3):
        wait_mem(); cmd = f"{PY} -I scripts/train8.py {name} --total {total} --seg-end {seg_end} --workers 4 --init {init} --lr-enc {lr}"
        t0 = time.time(); log("seg_start", stage=name, seg_end=seg_end, total=total, attempt=attempt); rc = run(cmd, f"logs/run_{name}.out")
        st = last_step(name); log("seg_end", stage=name, exit=rc, step=st, minutes=round((time.time() - t0) / 60))
        if os.path.exists(f"{V8}/runs/{name}/final.pt") and st >= seg_end: return True
        if time.time() > DL: return False
        log("seg_crashed_retry", stage=name); time.sleep(60)
    return False
def dry(name, init, lr):
    log("dry_start", stage=name); rc = run(f"{PY} -I scripts/train8.py dry_{name} --total 30 --seg-end 30 --workers 4 --init {init} --lr-enc {lr}", f"logs/dry_{name}.log"); ok = os.path.exists(f"{V8}/runs/dry_{name}/final.pt"); log("dry_end", stage=name, exit=rc, ok=ok); return ok
log("runner_start", pid=os.getpid(), deadline="2026-12-15 11:00")
init = V6_INIT = R2 + "/listener_v6/runs/c5_chk/final.pt"; name = "T1"
if not dry(name, init, 2e-5): log("dry_failed_abort_phase1"); 
else:
    for seg in (2000, 4000, 6000):
        if time.time() > DL - 5400: break
        if segment(name, 6000, seg, init, 2e-5): evaluate(name, "T1", seg)
base = f"{V8}/runs/T1/final.pt"; k = 0
while time.time() < DL - 5400 and os.path.exists(base):   # extension rounds: 2000 steps each from the newest snapshot, lower LR
    k += 1; nm = f"T2_{k}"
    if not dry(nm, base, 1e-5): log("dry_failed_skip_round", stage=nm); time.sleep(600); continue
    if segment(nm, 2000, 2000, base, 1e-5): evaluate(nm, nm, 2000); base = f"{V8}/runs/{nm}/final.pt"
log("runner_end", reason="deadline_or_no_time")

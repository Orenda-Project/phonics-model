"""listener v9 queue (runs ON SPARK, detached, nice 10): ONE listener run at a time; a run starts only when `free -g` available >= START_GB, is checked again after it started
and killed BY PID (never pkill) if available falls below 40 GB; polls every 10 min while waiting; resumes from the 500-step checkpoints.  python -I queue9.py"""
import os, sys, json, time, subprocess, signal
V9 = os.path.expanduser("~/kamal/phonics-model/round2/listener_v9"); V7 = V9.replace("listener_v9", "listener_v7"); os.chdir(V9)
PY = os.path.expanduser("~/kamal/sound-garden-listen/venv/bin/python"); ENV = dict(os.environ, HF_HUB_OFFLINE="1", PCREP="8"); LOG = V9 + "/logs/queue9.log"
now = lambda: time.strftime("%Y-%m-%d %H:%M:%S")
def log(ev, **kv): open(LOG, "a").write(f"{now()} {ev} " + " ".join(f"{k}={v}" for k, v in kv.items()) + "\n")
def avail(): return int(subprocess.check_output("free -g | awk '/^Mem/{print $7}'", shell=True).decode().strip())
START_GB = 46; MIN_GB = 40
BASE = ["--teacher", "../listener_v6/runs/c5_chk/final.pt", "--verifier", "../listener_v6/runs/c5_chk/verifier.pt", "--bs", "96", "--workers", "4", "--ckpt-every", "500", "--sizes", "3mb,5mb", "--narrow", "0.35"]
# name, list, data arms, packs, init, steps, lr
STAGES = [("v9all", "all", "hil,r2,r3,chk,pcoll,ln7", "work/nnces,work/l2arctic,work/elit", "X1", 6000, "6e-4"),
          ("v9clean", "clean", "hil,chk", "work/nnces", "", 10000, "2e-3")]
def step_of(n): p = f"runs/{n}/step.txt"; return int(open(p).read()) if os.path.exists(p) else 0
def run_once(name, lst, data, packs, init, steps, lr, dry=False):
    s0 = 0 if dry else step_of(name); nm = "dry_" + name if dry else name; st = 30 if dry else steps
    cmd = ["nice", "-n", "10", PY, "-I", V9 + "/scripts/train_tiny9.py"] + BASE + ["--list", lst, "--data", data, "--packs", packs, "--steps", str(st), "--name", nm, "--lr", lr, "--seed", "41"]
    i = (name if s0 > 0 else init) if not dry else init
    if i: cmd += ["--init", i]
    if s0 > 0: cmd += ["--start", str(s0)]
    if dry: cmd[cmd.index("--ckpt-every") + 1] = "1000"
    while avail() < START_GB:
        log("wait_mem", avail_gb=avail(), stage=nm); time.sleep(600)
    out = open(f"logs/train_{nm}.log", "a"); pr = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=ENV, cwd=V7); log("start", stage=nm, pid=pr.pid, from_step=s0, to=st, avail_gb=avail())
    t0 = time.time(); killed = False; hist = []
    while pr.poll() is None:
        time.sleep(60); hist = (hist + [avail()])[-3:]   # guard: max of the last 3 readings (one per minute) must be low, never a single reading; no check during the first 5 min of startup
        if time.time() - t0 > 300 and len(hist) == 3 and max(hist) < MIN_GB: log("kill_low_mem", pid=pr.pid, avail_gb=hist); pr.send_signal(signal.SIGTERM); killed = True; time.sleep(20); break
    log("end", stage=nm, rc=pr.poll(), step=step_of(nm), killed=killed); return killed
for (name, lst, data, packs, init, steps, lr) in STAGES:
    if step_of(name) >= steps: log("skip_done", stage=name); continue
    if step_of(name) == 0:
        while run_once(name, lst, data, packs, init, steps, lr, dry=True): pass
        if "training done" not in open(f"logs/train_dry_{name}.log").read(): log("dry_failed", stage=name); continue
    for att in range(20):
        if not run_once(name, lst, data, packs, init, steps, lr): break
    log("stage_done", stage=name, step=step_of(name))
log("queue_end")

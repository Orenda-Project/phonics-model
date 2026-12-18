"""listener v10 queue (runs ON SPARK, detached, nice 10): ONE listener run at a time, stages read from stages10.json each loop (append to add work; never stops, idles only when the list is empty).
Memory guard: start needs >= 44 GB available; after the first 5 min kill BY PID only if 3 consecutive minute readings are < 40 GB. Resumes from the 500-step checkpoints. Eval (CPU) runs in a thread while the next job trains."""
import os, sys, json, time, subprocess, signal, threading
V9 = os.path.expanduser("~/kamal/phonics-model/round2/listener_v9"); V7 = V9.replace("listener_v9", "listener_v7"); os.chdir(V9)
PY = os.path.expanduser("~/kamal/sound-garden-listen/venv/bin/python"); ENV = dict(os.environ, HF_HUB_OFFLINE="1", PCREP="8"); LOG = V9 + "/logs/queue10.log"
now = lambda: time.strftime("%Y-%m-%d %H:%M:%S")
def log(ev, **kv): open(LOG, "a").write(f"{now()} {ev} " + " ".join(f"{k}={v}" for k, v in kv.items()) + "\n")
def avail(): return int(subprocess.check_output("free -g | awk '/^Mem/{print $7}'", shell=True).decode().strip())
START_GB = 44; MIN_GB = 40
BASE = ["--teacher", "../listener_v6/runs/c5_chk/final.pt", "--verifier", "../listener_v6/runs/c5_chk/verifier.pt", "--bs", "96", "--workers", "4", "--ckpt-every", "500", "--sizes", "3mb,5mb", "--narrow", "0.35"]
DATA = "hil,r2,r3,chk,pcoll,ln7"; PACKS = "work/nnces,work/l2arctic,work/elit"
def step_of(n): p = f"runs/{n}/step.txt"; return int(open(p).read()) if os.path.exists(p) else 0
def stages(): return json.load(open(V9 + "/stages10.json"))
def run_once(S):
    name = S["name"]; s0 = step_of(name); st = S["steps"]
    cmd = ["nice", "-n", "10", PY, "-I", f"{V9}/scripts/{S["script"]}"] + BASE + ["--list", S["list"], "--data", DATA, "--packs", PACKS, "--steps", str(st), "--name", name, "--lr", S["lr"], "--seed", str(S["seed"])]
    if S.get("poswt", 1.0) != 1.0 or S["script"] == "train_tiny10.py": cmd += ["--poswt", str(S.get("poswt", 1.0))]
    i = name if s0 > 0 else S["init"]
    if i: cmd += ["--init", i]
    if s0 > 0: cmd += ["--start", str(s0)]
    while avail() < START_GB: log("wait_mem", avail_gb=avail(), stage=name); time.sleep(300)
    out = open(f"logs/train_{name}.log", "a"); pr = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=ENV, cwd=V7); log("start", stage=name, pid=pr.pid, from_step=s0, to=st, avail_gb=avail(), lr=S["lr"], init=i)
    t0 = time.time(); hist = []; killed = False
    while pr.poll() is None:
        time.sleep(60); hist = (hist + [avail()])[-3:]
        if time.time() - t0 > 300 and len(hist) == 3 and max(hist) < MIN_GB: log("kill_low_mem", pid=pr.pid, avail_gb=hist); pr.send_signal(signal.SIGTERM); killed = True; time.sleep(20); break
    log("end", stage=name, rc=pr.poll(), step=step_of(name), killed=killed)
def evaluate(name):
    sh = lambda c, o: subprocess.call(c, shell=True, stdout=open(o, "a"), stderr=subprocess.STDOUT, env=dict(ENV, CUDA_VISIBLE_DEVICES=""), cwd=V9)
    os.makedirs(f"export/{name}", exist_ok=True)
    sh(f"nice -n 10 {PY} -I {V7}/scripts/export_tiny7.py runs/{name} export/{name}", f"logs/export_{name}.log")
    for sz in ("3mb", "5mb"):
        f = f"{V9}/export/{name}/listener_v7_tiny_{sz}.onnx"
        if os.path.exists(f): sh(f"nice -n 10 bash {V7}/scripts/eval_model7.sh {name}_{sz} {f}", f"logs/eval_{name}_{sz}.log")
    need = [f"{V9}/export/{name}/listener_v7_tiny_{z}.onnx" for z in ("3mb", "5mb")] + [f"{V7}/preds/calib_{name}_{z}.json" for z in ("3mb", "5mb")]
    miss = [os.path.basename(p) for p in need if not os.path.exists(p)]
    log("eval_FAILED_missing" if miss else "eval_done", stage=name, missing=",".join(miss))
    if not miss:
        subprocess.call(f"{PY} -I {V9}/scripts/pick9.py > logs/pick10.out 2>&1", shell=True); log("pick_done", best=open(V9 + "/BEST_LISTENER.txt").readline().strip())
log("queue10_start", pid=os.getpid()); EV = set()
def ev(n):
    if n in EV: return
    EV.add(n); threading.Thread(target=evaluate, args=(n,), daemon=True).start()
while True:
    todo = [S for S in stages() if step_of(S['name']) < S['steps'] and not os.path.exists('logs/fail_' + S['name'])]
    for S in stages():   # finished but never evaluated
        if step_of(S['name']) >= S['steps'] and not os.path.exists('logs/eval_' + S['name'] + '_3mb.log'): ev(S['name'])
    if not todo: time.sleep(120); continue
    S = todo[0]
    for att in range(5):
        run_once(S)
        if step_of(S["name"]) >= S["steps"]: break
    if step_of(S["name"]) < S["steps"]: open(f"logs/fail_{S["name"]}", "w").write("incomplete after 5 attempts\n"); log("stage_failed", stage=S["name"]); continue
    log("stage_done", stage=S["name"]); log("gpu_next")
    ev(S["name"])

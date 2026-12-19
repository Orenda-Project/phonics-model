"""listener v10 queue (runs ON SPARK, detached, nice 10): ONE listener run at a time, stages read from stages10.json each loop (append to add work; never stops, idles only when the list is empty).
Memory guard: start needs >= 44 GB available; after the first 5 min kill BY PID only if 3 consecutive minute readings are < 40 GB. Resumes from the 500-step checkpoints. Eval (CPU) runs in a thread while the next job trains."""
import os, sys, json, time, subprocess, signal, threading
STOPFILE = os.path.expanduser("~/kamal/phonics-model/STOP_NEW")   # Kamal's stop switch: `touch ~/kamal/phonics-model/STOP_NEW` = no NEW stage starts and none is generated (a running stage finishes); `rm` it to continue
V9 = os.path.expanduser("~/kamal/phonics-model/round2/listener_v9"); V7 = V9.replace("listener_v9", "listener_v7"); os.chdir(V9)
PY = os.path.expanduser("~/kamal/sound-garden-listen/venv/bin/python"); ENV = dict(os.environ, HF_HUB_OFFLINE="1", PCREP="8"); LOG = V9 + "/logs/queue10.log"
now = lambda: time.strftime("%Y-%m-%d %H:%M:%S")
def log(ev, **kv): open(LOG, "a").write(f"{now()} {ev} " + " ".join(f"{k}={v}" for k, v in kv.items()) + "\n")
def avail(): return int(int([l for l in open("/proc/meminfo") if l.startswith("MemAvailable")][0].split()[1]) / 1e6)   # GB; /proc read (the old free|awk call crashed once)
START_GB = 44; MIN_GB = 40
# 12-18 LANE B: a second concurrent stage (bigger students, stage field "lane": "B"). Rules: start only when MemAvailable >= 40 + peak, other users GPU memory <= 8 GB; it is the FIRST to yield (kills itself below 42 GB, lane A keeps the old 40 GB rule), so the box never goes under 40 GB free.
B_PEAK_GB = 12; B_START_GB = MIN_GB + B_PEAK_GB; B_MIN_GB = 42; B_MAX_FG = 8.0
def foreign_gb():
    t = 0.0
    try: out = subprocess.check_output("nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader,nounits", shell=True, timeout=30).decode()
    except Exception: return 0.0
    for l in out.splitlines():
        try:
            pid, m = [x.strip() for x in l.split(",")]; cmd = open(f"/proc/{pid}/cmdline").read().replace("\0", " ")
            if "/kamal/" not in cmd and "sound-garden" not in cmd and "r10" not in cmd: t += float(m) / 1024
        except Exception: pass
    return t

def claim_start(cool=420):
    """Shared by the speaker queue and the listener queue: only ONE lane-B job may start per `cool` seconds, so two queues can never both start on the same free-memory reading (a new job spikes memory in its first minutes)."""
    import fcntl
    with open(os.path.expanduser("~/kamal/phonics-model/round2/laneb_start.lock"), "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        if time.time() - os.fstat(f.fileno()).st_mtime < cool: return False
        os.utime(f.fileno(), None); return True
SIZES = ("3mb", "5mb", "10mb", "20mb")
def alive(name):   # a train process of this stage already running (queue restarted while it trained): adopt it, never start a duplicate
    return [l.split(None, 1)[0] for l in subprocess.run(["ps", "-eo", "pid,cmd"], capture_output=True, text=True).stdout.splitlines() if ("train_tiny" in l or "train_teacher" in l) and f"--name {name} " in l and "python" in l]
def sizes_of(S): return S.get("sizes", "3mb,5mb").split(",")
BASE = ["--teacher", "../listener_v6/runs/c5_chk/final.pt", "--verifier", "../listener_v6/runs/c5_chk/verifier.pt", "--bs", "96", "--workers", "4", "--ckpt-every", "500", "--sizes", "3mb,5mb", "--narrow", "0.35"]
DATA = "hil,r2,r3,chk,pcoll,ln7"; PACKS = "work/nnces,work/l2arctic,work/elit"
def step_of(n): p = f"runs/{n}/step.txt"; return int(open(p).read()) if os.path.exists(p) else 0
def stages(): return json.load(open(V9 + "/stages10.json"))
sys.path.insert(0, V9 + "/scripts"); import gen10   # weekend generator: when a lane has no pending stage, append a new one (history stays in stages10.json)
GLOCK = threading.Lock(); EVDONE = set()
def append_stage(lane):
    """Under a lock: re-read stages10.json, generate the next stage for `lane`, write it back atomically (backup stages10.json.bak_gen once)."""
    with GLOCK:
        st = stages(); c = gen10.next_stage(lane, st); st.append(c)
        if not os.path.exists(V9 + "/stages10.json.bak_gen"): open(V9 + "/stages10.json.bak_gen", "w").write(open(V9 + "/stages10.json").read())
        open(V9 + "/stages10.json.tmp", "w").write(json.dumps(st, indent=1)); os.replace(V9 + "/stages10.json.tmp", V9 + "/stages10.json"); return c
def build_cmd(S, s0=0):
    """the training command of a stage + its environment (pure; also used by the smoke tests). Student stages: BASE flags (teacher / verifier overridable per stage), per-stage env shares and extra args. Teacher stage (train_teacher11.py): its own flags, no student flags."""
    name = S["name"]; env_s = dict(ENV, **{k: str(v) for k, v in S.get("env", {}).items()})
    if S["script"].startswith("train_teacher"):
        cmd = ["nice", "-n", "10", PY, "-I", f"{V9}/scripts/{S['script']}", "--name", name, "--steps", str(S["steps"]), "--seed", str(S["seed"]), "--init", S["init"]] + [str(x) for x in S.get("args", [])]
        return cmd, env_s
    base = list(BASE); base[base.index("--sizes") + 1] = ",".join(sizes_of(S))
    if S.get("teacher"): base[base.index("--teacher") + 1] = S["teacher"]
    if S.get("verifier"): base[base.index("--verifier") + 1] = S["verifier"]
    cmd = ["nice", "-n", "10", PY, "-I", f"{V9}/scripts/{S['script']}"] + base + ["--list", S["list"], "--data", DATA, "--packs", PACKS, "--steps", str(S["steps"]), "--name", name, "--lr", S["lr"], "--seed", str(S["seed"])]
    if S.get("poswt", 1.0) != 1.0 or S["script"] == "train_tiny10.py": cmd += ["--poswt", str(S.get("poswt", 1.0))]
    cmd += [str(x) for x in S.get("args", [])]
    i = name if s0 > 0 else S["init"]
    if i: cmd += ["--init", i]
    if s0 > 0: cmd += ["--start", str(s0)]
    return cmd, env_s
def run_once(S):
    name = S["name"]
    if S.get("avg"):   # averaged-checkpoint stage: CPU only, no training
        subprocess.call([PY, "-I", f"{V9}/scripts/avg10.py", name, str(S["steps"]), S.get("sizes", "3mb"), ",".join(S["avg"])], stdout=open(f"logs/train_{name}.log", "a"), stderr=subprocess.STDOUT, env=dict(ENV, CUDA_VISIBLE_DEVICES=""), cwd=V9); log("avg_done", stage=name, members=",".join(S["avg"])); return
    s0 = step_of(name); st = S["steps"]; laneB = S.get("lane", "A") == "B"; floor = B_MIN_GB if laneB else MIN_GB
    pids = alive(name)
    if pids:
        log("adopt_running", stage=name, pid=pids[0])
        while alive(name): time.sleep(30)
        log("end_adopted", stage=name, step=step_of(name)); return
    cmd, env_s = build_cmd(S, s0)
    i = cmd[cmd.index("--init") + 1] if "--init" in cmd else ""
    while True:
        if laneB:
            need = MIN_GB + S.get("peak_gb", B_PEAK_GB)   # the teacher stage declares a bigger peak
            if avail() >= need and foreign_gb() <= B_MAX_FG and claim_start(): break
            log("laneB_wait", avail_gb=avail(), need=need, foreign_gpu_gb=round(foreign_gb(), 1), max_foreign=B_MAX_FG, stage=name); time.sleep(300)
        else:
            if avail() >= START_GB: break
            log("wait_mem", avail_gb=avail(), stage=name); time.sleep(300)
    out = open(f"logs/train_{name}.log", "a"); pr = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=env_s, cwd=V7); log("start", stage=name, pid=pr.pid, from_step=s0, to=st, avail_gb=avail(), lr=S["lr"], init=i)
    t0 = time.time(); hist = []; killed = False
    while pr.poll() is None:
        time.sleep(60); hist = (hist + [avail()])[-3:]
        if time.time() - t0 > 300 and len(hist) == 3 and max(hist) < floor: log("kill_low_mem", pid=pr.pid, avail_gb=hist); pr.send_signal(signal.SIGTERM); killed = True; time.sleep(20); break
    log("end", stage=name, rc=pr.poll(), step=step_of(name), killed=killed)
def evaluate(name):
    sh = lambda c, o: subprocess.call(c, shell=True, stdout=open(o, "a"), stderr=subprocess.STDOUT, env=dict(ENV, CUDA_VISIBLE_DEVICES=""), cwd=V9)
    os.makedirs(f"export/{name}", exist_ok=True); SZ = [z for z in SIZES if os.path.exists(f"runs/{name}/{z}.pt")] or ["3mb", "5mb"]
    sh(f"nice -n 10 {PY} -I {V7}/scripts/export_tiny7.py runs/{name} export/{name}", f"logs/export_{name}.log")
    for sz in SZ:
        f = f"{V9}/export/{name}/listener_v7_tiny_{sz}.onnx"
        if os.path.exists(f): sh(f"nice -n 10 bash {V7}/scripts/eval_model7.sh {name}_{sz} {f}", f"logs/eval_{name}_{sz}.log")
    need = [f"{V9}/export/{name}/listener_v7_tiny_{z}.onnx" for z in SZ] + [f"{V7}/preds/calib_{name}_{z}.json" for z in SZ]
    miss = [os.path.basename(p) for p in need if not os.path.exists(p)]
    log("eval_FAILED_missing" if miss else "eval_done", stage=name, missing=",".join(miss)); EVDONE.add(name)
    if not miss:
        subprocess.call(f"{PY} -I {V9}/scripts/pick9.py > logs/pick10.out 2>&1", shell=True); log("pick_done", best=open(V9 + "/BEST_LISTENER.txt").readline().strip())
EV = set()
def ev(n):
    if n in EV: return
    EV.add(n); threading.Thread(target=evaluate, args=(n,), daemon=True).start()
T_IDLE = {}; T_GEN = {}
def lane_loop(lane):
  while True:
      todo = [S for S in stages() if S.get("lane", "A") == lane and step_of(S['name']) < S['steps'] and not os.path.exists('logs/fail_' + S['name'])]
      for S in stages():   # finished but never evaluated (any lane; ev() dedups); teacher stages (no_eval) have no student to export
          if step_of(S['name']) >= S['steps'] and not S.get("no_eval") and not os.path.exists('logs/eval_' + S['name'] + '_' + sizes_of(S)[0] + '.log'): ev(S['name'])
      if os.path.exists(STOPFILE): time.sleep(120); continue   # STOP_NEW: nothing new starts, nothing is generated
      if not todo:
          if lane == "B" and any(n in EV and n not in EVDONE for n in [S["name"] for S in stages() if S.get("lane") == "B"]) and time.time() - T_IDLE.setdefault(lane, time.time()) < 1200: time.sleep(60); continue   # let the newest bigger run finish its eval first (up to 20 min) so the next stage continues from the best bigger one
          if time.time() - T_GEN.get(lane, 0) < 600: time.sleep(120); continue   # at most one generated stage per lane per 10 min (a stage that fails at once must not spin the generator)
          T_GEN[lane] = time.time()
          try: c = append_stage(lane); log("gen_stage", lane=lane, stage=c["name"], init=c.get("init"), lr=c.get("lr"), seed=c.get("seed"), steps=c.get("steps"), sizes=c.get("sizes"), avg=",".join(c.get("avg", [])))
          except Exception as e: log("gen_error", lane=lane, err=repr(e)); time.sleep(120)
          T_IDLE.pop(lane, None); continue
      S = todo[0]
      for att in range(5):
          run_once(S)
          if step_of(S["name"]) >= S["steps"]: break
      if step_of(S["name"]) < S["steps"]: open(f"logs/fail_{S["name"]}", "w").write("incomplete after 5 attempts\n"); log("stage_failed", stage=S["name"]); continue
      log("stage_done", stage=S["name"]); log("gpu_next")
      if not S.get("no_eval"): ev(S["name"])
if __name__ == "__main__":
    log("queue10_start", pid=os.getpid())
    threading.Thread(target=lane_loop, args=("B",), daemon=True).start()   # lane B: bigger students / the teacher fix, runs beside lane A when memory and the box allow
    lane_loop("A")

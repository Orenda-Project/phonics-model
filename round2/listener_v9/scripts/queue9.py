"""listener v9 queue (runs ON SPARK, detached, nice 10): ONE listener run at a time; a run starts only when `free -g` available >= START_GB, is checked again after it started
and killed BY PID (never pkill) if available falls below 40 GB; polls every 10 min while waiting; resumes from the 500-step checkpoints.  python -I queue9.py"""
import os, sys, json, time, subprocess, signal
V9 = os.path.expanduser("~/kamal/phonics-model/round2/listener_v9"); V7 = V9.replace("listener_v9", "listener_v7"); os.chdir(V9)
PY = os.path.expanduser("~/kamal/sound-garden-listen/venv/bin/python"); ENV = dict(os.environ, HF_HUB_OFFLINE="1", PCREP="8"); LOG = V9 + "/logs/queue9.log"
now = lambda: time.strftime("%Y-%m-%d %H:%M:%S")
def log(ev, **kv): open(LOG, "a").write(f"{now()} {ev} " + " ".join(f"{k}={v}" for k, v in kv.items()) + "\n")
def avail(): return int(subprocess.check_output("free -g | awk '/^Mem/{print $7}'", shell=True).decode().strip())
START_GB = 44; MIN_GB = 40
import datetime
CUTOFF = datetime.datetime(2026, 12, 18, 8, 30, tzinfo=datetime.timezone(datetime.timedelta(hours=5))).timestamp()   # no new job starts after 08:30 PKT 12-18
FINAL_END = CUTOFF + 1800   # a job must be estimated (1.5 s/step) to end by 09:00 PKT so eval + BEST_LISTENER.txt are final by 09:15; MIN_GB = 40
BASE = ["--teacher", "../listener_v6/runs/c5_chk/final.pt", "--verifier", "../listener_v6/runs/c5_chk/verifier.pt", "--bs", "96", "--workers", "4", "--ckpt-every", "500", "--sizes", "3mb,5mb", "--narrow", "0.35"]
# name, list, data arms, packs, init, steps, lr
STAGES_ALL = [("v9all", "all", "hil,r2,r3,chk,pcoll,ln7", "work/nnces,work/l2arctic,work/elit", "X1", 6000, "6e-4"),
          ("v9clean", "clean", "hil,chk", "work/nnces", "", 10000, "2e-3"),
          ("v9allc", "clean", "hil,chk", "work/nnces", "v9all", 8000, "2e-4")]   # v9all continued on the clean list at a lower lr (weights still carry the all-list history)
def step_of(n): p = f"runs/{n}/step.txt"; return int(open(p).read()) if os.path.exists(p) else 0
def run_once(name, lst, data, packs, init, steps, lr, dry=False):
    s0 = 0 if dry else step_of(name); nm = "dry_" + name if dry else name; st = 30 if dry else steps
    cmd = ["nice", "-n", "10", PY, "-I", V9 + "/scripts/train_tiny9.py"] + BASE + ["--list", lst, "--data", data, "--packs", packs, "--steps", str(st), "--name", nm, "--lr", lr, "--seed", "41"]
    i = (name if s0 > 0 else init) if not dry else init
    if i: cmd += ["--init", i]
    if s0 > 0: cmd += ["--start", str(s0)]
    if dry: cmd[cmd.index("--ckpt-every") + 1] = "1000"
    if time.time() > CUTOFF or (not dry and time.time() + (st - s0) * 1.5 > FINAL_END): log("cutoff_no_new_job", stage=nm, reason="after 08:30 or would end after 09:00 PKT"); return None
    while avail() < START_GB:
        if time.time() > CUTOFF or (not dry and time.time() + (st - s0) * 1.5 > FINAL_END): log("cutoff_no_new_job", stage=nm, reason="after 08:30 or would end after 09:00 PKT"); return None
        log("wait_mem", avail_gb=avail(), stage=nm); time.sleep(600)
    out = open(f"logs/train_{nm}.log", "a"); pr = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=ENV, cwd=V7); log("start", stage=nm, pid=pr.pid, from_step=s0, to=st, avail_gb=avail())
    t0 = time.time(); killed = False; hist = []
    while pr.poll() is None:
        time.sleep(60); hist = (hist + [avail()])[-3:]   # guard: max of the last 3 readings (one per minute) must be low, never a single reading; no check during the first 5 min of startup
        if time.time() - t0 > 300 and len(hist) == 3 and max(hist) < MIN_GB: log("kill_low_mem", pid=pr.pid, avail_gb=hist); pr.send_signal(signal.SIGTERM); killed = True; time.sleep(20); break
    log("end", stage=nm, rc=pr.poll(), step=step_of(nm), killed=killed); return killed
ADOPT = os.environ.get("V9_ADOPT_PID")   # a run started by the previous queue process: wait for it (never start a second run), then continue
_t0 = time.time(); _h = []
while ADOPT and os.path.exists(f"/proc/{ADOPT}"):   # same guard as run_once: max of 3 minute-readings below 40 GB (after 5 min) -> SIGTERM by pid
    time.sleep(60); _h = (_h + [avail()])[-3:]
    if time.time() - _t0 > 300 and len(_h) == 3 and max(_h) < MIN_GB: log("kill_low_mem_adopted", pid=ADOPT, avail_gb=_h); os.kill(int(ADOPT), signal.SIGTERM); time.sleep(20); break
if ADOPT: log("adopted_run_ended", pid=ADOPT, step=step_of("v9all"))
STAGES = [x for x in STAGES_ALL if x[0] in os.environ.get("V9_STAGES", "v9all").split(",")]   # v9clean stays defined; start it later with V9_STAGES=v9clean
def evaluate(name):
    sh = lambda c, o: subprocess.call(c, shell=True, stdout=open(o, "a"), stderr=subprocess.STDOUT, env=dict(ENV, CUDA_VISIBLE_DEVICES=""))
    os.makedirs(f"export/{name}", exist_ok=True)
    sh(f"nice -n 10 {PY} -I {V7}/scripts/export_tiny7.py {V9}/runs/{name} {V9}/export/{name}", f"logs/export_{name}.log")
    for sz in ("3mb", "5mb"):
        f = f"{V9}/export/{name}/listener_v7_tiny_{sz}.onnx"
        if os.path.exists(f): sh(f"nice -n 10 bash {V7}/scripts/eval_model7.sh {name}_{sz} {f}", f"logs/eval_{name}_{sz}.log")
    need = [f"{V9}/export/{name}/listener_v7_tiny_{z}.onnx" for z in ("3mb", "5mb")] + [f"{V7}/preds/calib_{name}_{z}.json" for z in ("3mb", "5mb")]
    miss = [p for p in need if not os.path.exists(p)]
    log("eval_FAILED_missing" if miss else "eval_done", stage=name, missing=",".join(os.path.basename(p) for p in miss))
    subprocess.call(f"{PY} -I {V9}/scripts/pick9.py > logs/pick9.out 2>&1", shell=True); log("pick_done", best=open(V9 + "/BEST_LISTENER.txt").readline().strip())
for (name, lst, data, packs, init, steps, lr) in STAGES:
    if step_of(name) >= steps:
        log("skip_done", stage=name)
        if not os.path.exists(f"logs/eval_{name}_3mb.log"): log("gpu_free", stage=name); evaluate(name)
        continue
    if step_of(name) == 0:
        while run_once(name, lst, data, packs, init, steps, lr, dry=True): pass
        if not os.path.exists(f"logs/train_dry_{name}.log"): continue   # cutoff reached before the dry run
        if "training done" not in open(f"logs/train_dry_{name}.log").read(): log("dry_failed", stage=name); continue
    for att in range(20):
        if not run_once(name, lst, data, packs, init, steps, lr): break
    log("stage_done", stage=name, step=step_of(name))
    if step_of(name) >= steps: log("gpu_free", stage=name); evaluate(name)   # eval and export are CPU only; the GPU is free from gpu_free
def t1c(n):
    try: m = json.load(open(f"{V7}/preds/calib_{n}_3mb.json"))["methods"]["M3"]["T1c_clean"]; return m["accept_correct"] if m["wrong_accept_macro"] <= 0.10 else -1
    except Exception: return -1
if "v9allc" in [x[0] for x in STAGES]:   # overnight: extend the best v9 run (clean list, lr 1e-4, 3000 steps) while the last one still improved; stop at the cutoff or after a flat score
    k = 0; prev = None
    while time.time() < CUTOFF:
        cand = {n: t1c(n) for n in ("v9all", "v9clean", "v9allc") + tuple(f"v9x{i}" for i in range(1, k + 1))}; b = max(cand, key=cand.get)
        if prev is not None and cand[b] <= prev + 0.005: log("extension_stop_flat", best=b, score=cand[b]); break
        prev = cand[b]; k += 1; nm = f"v9x{k}"; log("extend", stage=nm, from_run=b, score=cand[b])
        r = run_once(nm, "clean", "hil,chk", "work/nnces", b, 3000, "1e-4")
        if r is None: break
        if step_of(nm) >= 3000: evaluate(nm)
        else: log("extension_incomplete", stage=nm); break
log("queue_end")

"""overnight queue for listener v8 (runs ON SPARK, detached): stages one at a time, 4 workers, nice 10, dry-start each, eval each, until the deadline.  python -I queue7.py"""
import os, sys, json, time, subprocess, re, glob, datetime
V7 = os.path.expanduser("~/kamal/phonics-model/round2/listener_v7"); os.chdir(V7); PY = os.path.expanduser("~/kamal/sound-garden-listen/venv/bin/python")
ENV = dict(os.environ, HF_HUB_OFFLINE="1"); LOG = V7 + "/logs/overnight_status.log"; RES = V7 + "/logs/overnight_results.md"; STATE = V7 + "/logs/overnight_state.json"
DEADLINE = datetime.datetime(2026, 12, 15, 11, 0, tzinfo=datetime.timezone(datetime.timedelta(hours=5))).timestamp(); SPS = 1.8   # assumed s/step, replaced by measurements
now = lambda: time.strftime("%Y-%m-%d %H:%M:%S")
def log(ev, **kv): open(LOG, "a").write(f"{now()} {ev} " + " ".join(f"{k}={v}" for k, v in kv.items()) + "\n")
def avail(): return int(subprocess.check_output("free -g | awk '/^Mem/{print $7}'", shell=True).decode().strip())
def wait_mem():
    while avail() < 40:
        log("wait_mem", avail_gb=avail()); time.sleep(120)
        if time.time() > DEADLINE: return False
    return True
def sh(cmd, out=None, env=None):
    with open(out, "a") if out else open(os.devnull, "w") as f: return subprocess.call(cmd, shell=True, stdout=f, stderr=subprocess.STDOUT, env=env or ENV)
state = json.load(open(STATE)) if os.path.exists(STATE) else {"runs": {}}
def save(): json.dump(state, open(STATE, "w"), indent=1)
def score(name, sizes):   # T1c clean accepted at <=10% wrong accepted (M3, 3 MB if present)
    best = -1
    for sz in sizes:
        p = f"preds/calib_{name}_{sz}.json"
        if os.path.exists(p):
            m = json.load(open(p))["methods"]["M3"]["T1c_clean"]
            if m["wrong_accept_macro"] <= 0.10: best = max(best, m["accept_correct"] if sz == "3mb" else m["accept_correct"] - 0.02)
    return best
def evaluate(name, sizes):
    lines = [f"\n## {name}  ({now()})\n"]; sh(f"CUDA_VISIBLE_DEVICES= nice -n 10 {PY} -I scripts/export_tiny7.py runs/{name} work/exp{name}", f"logs/export_{name}.log")
    for sz in sizes:
        f = f"work/exp{name}/listener_v7_tiny_{sz}.onnx"
        if not os.path.exists(f): lines.append(f"- {sz}: export missing"); continue
        out = subprocess.run(f"nice -n 10 bash scripts/eval_model7.sh {name}_{sz} {f}", shell=True, capture_output=True, text=True, env=dict(ENV, CUDA_VISIBLE_DEVICES="")).stdout
        lines.append(f"### {sz}\n```\n" + "\n".join(l[:600] for l in out.splitlines() if l.startswith(("M3", "top1", "ear M3")) or "[pc]" in l) + "\n```")
    open(RES, "a").write("\n".join(lines) + "\n"); sc = score(name, sizes); state["runs"][name]["score"] = sc; save(); log("eval_done", stage=name, score_T1c_accept_at_le10wrong=sc)
BASE = ["--teacher", "../listener_v6/runs/c5_chk/final.pt", "--verifier", "../listener_v6/runs/c5_chk/verifier.pt", "--bs", "96", "--workers", "4", "--ckpt-every", "500", "--packs", "work/nnces,work/l2arctic,work/elit"]
DATA = "hil,r2,r3,chk,pcoll,ln7"
def train(name, init, steps, lr, seed, sizes="1mb,3mb,5mb", narrow=0.35, pcrep=8, mix=""):
    sz = sizes.split(","); state["runs"].setdefault(name, dict(sizes=sz, steps=steps, init=init)); save()
    stepf = f"runs/{name}/step.txt"; start = int(open(stepf).read()) if os.path.exists(stepf) else 0
    if start >= steps: log("stage_skip_done", stage=name); return
    def cmd(nm, st, init_, start_, tag=""):
        c = [PY, "-I", "scripts/train_tiny7.py"] + BASE + ["--data", DATA, "--steps", str(st), "--name", nm, "--sizes", sizes, "--lr", str(lr), "--seed", str(seed), "--narrow", str(narrow)]
        if mix: c += ["--mix", mix]
        if init_: c += ["--init", init_]
        if start_: c += ["--start", str(start_)]
        return "nice -n 10 " + " ".join(c)
    if not wait_mem(): return
    env = dict(ENV, PCREP=str(pcrep)); log("dry_start", stage=name)   # 30-step dry run of the exact flags
    dcmd = cmd("dry_" + name, 30, init if start == 0 else name, 0).replace("--ckpt-every 500", "--ckpt-every 1000")
    rc = sh(dcmd, f"logs/dry_{name}.log", env); ok = "training done" in open(f"logs/dry_{name}.log").read()
    log("dry_end", stage=name, exit=rc, ok=ok)
    if not ok: log("stage_skipped_bad_flags", stage=name); return
    for attempt in range(2):
        if not wait_mem(): return
        stepf_ = int(open(stepf).read()) if os.path.exists(stepf) else 0; t0 = time.time()
        log("stage_start", stage=name, attempt=attempt, from_step=stepf_, to_step=steps, est_end=time.strftime("%H:%M", time.localtime(time.time() + (steps - stepf_) * SPS)))
        rc = sh(cmd(name, steps, init if stepf_ == 0 else name, stepf_), f"logs/train_{name}.log", env)
        last = subprocess.run(f"grep -a '^step' logs/train_{name}.log | tail -1", shell=True, capture_output=True, text=True).stdout.strip()
        done = int(open(stepf).read()) if os.path.exists(stepf) else 0
        log("stage_end", stage=name, exit=rc, step=done, last=last.replace(" ", "_")[:80], minutes=round((time.time() - t0) / 60))
        if done >= steps - 1 or "training done" in open(f"logs/train_{name}.log").read()[-300:]: break
        log("stage_crashed_retry_from_checkpoint", stage=name)
    evaluate(name, sz)
def wait_pid_end():
    while subprocess.run("pgrep -f '[t]rain_tiny7.py.*--name F '", shell=True, capture_output=True).returncode == 0: time.sleep(30)
log("queue_start", pid=os.getpid(), deadline=time.strftime("%Y-%m-%d %H:%M", time.localtime(DEADLINE)))
wait_pid_end(); log("F2_ended", step=open("runs/F/step.txt").read())
state["runs"].setdefault("F", dict(sizes=["1mb", "3mb", "5mb"], steps=6000)); state["runs"].setdefault("E", dict(sizes=["1mb", "3mb", "5mb"], steps=6000)); save()
try: evaluate("F", ["3mb", "1mb", "5mb"])
except Exception as e: log("eval_error", stage="F", err=str(e)[:100])
state["runs"]["E"]["score"] = score("E", ["3mb", "1mb", "5mb"]); save()
best = max(("E", "F"), key=lambda n: state["runs"][n].get("score", -1)); log("init_choice", best=best, E=state["runs"]["E"].get("score"), F=state["runs"]["F"].get("score"))
PLAN = [("G", best, 6000, 1e-3, 21, "1mb,3mb,5mb", 0.35, 8, ""), ("H", "G", 10000, 8e-4, 22, "5mb", 0.35, 8, ""), ("I", "G", 8000, 8e-4, 23, "1mb,3mb,5mb", 0.5, 8, "0.30,0.14,0.10,0.10,0.36")]
for p in PLAN:
    if time.time() > DEADLINE - 3600: break
    try: train(*p)
    except Exception as e: log("stage_exception", stage=p[0], err=str(e)[:150])
k = 0
while time.time() < DEADLINE - 3600:   # extend the best run from its checkpoint; never idle
    k += 1; cand = {n: r for n, r in state["runs"].items() if r.get("score", -1) > -1 and os.path.exists(f"runs/{n}/step.txt")}
    b = max(cand, key=lambda n: cand[n]["score"]) if cand else best; rem_h = (DEADLINE - time.time()) / 3600; steps = int(min(4000, (rem_h - 0.4) * 3600 / SPS)); name = f"X{k}"
    log("extend", stage=name, from_run=b, steps=steps, score=cand.get(b, {}).get("score"))
    try: train(name, b, max(steps, 500), 4e-4, 30 + k, ",".join(state["runs"][b]["sizes"]), 0.35, 8, "")
    except Exception as e: log("stage_exception", stage=name, err=str(e)[:150]); time.sleep(300)
log("queue_end", reason="deadline")

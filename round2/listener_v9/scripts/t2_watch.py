"""T2 scorer for the v11 stages (runs ON SPARK, CPU only, nice 10, one model at a time; start: nohup python -I scripts/t2_watch.py &).
Polls stages10.json; for every stage whose name starts with a PREFIX (default pd) that has finished training AND been exported + T1c-evaluated by queue10.py, scores it on t2, cal and p7 (score_t2.py, ONNX, 5 TTA variants) and then runs analyze_t2.py against X1 / F / v10a / teacher_v6, writing logs/t2_analyze_<name>.log.
Sizes: 3mb -> model name <stage>, others -> <stage>_<size>. Stages named tf* are teachers: runs/<stage>/teacher_<stage>.pt is scored with `score_t2.py <stage> big ...` on t2 + p7 (the sets teacher_v6 has) when the stage is finished (verifier + package exist).   queue10.py is not touched: it still does the T1c eval (eval_model7.sh); this adds T2."""
import os, sys, json, time, subprocess
V9 = os.path.expanduser("~/kamal/phonics-model/round2/listener_v9"); V7 = V9.replace("listener_v9", "listener_v7"); os.chdir(V9)
PY = os.path.expanduser("~/kamal/sound-garden-listen/venv/bin/python"); PREFIX = tuple((sys.argv[1:] or ["pd", "td", "se", "tf"]))   # 12-19: pd (pseudo-label), td (distilled from a fixed teacher), se (strong hard negatives) = students on ONNX; tf = the fixed big teacher itself (GPU, score_t2.py "big" mode)
ENV = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1")
def step_of(n): p = f"runs/{n}/step.txt"; return int(open(p).read()) if os.path.exists(p) else 0
def log(*a): open("logs/t2_watch.log", "a").write(time.strftime("%F %T ") + " ".join(map(str, a)) + "\n")
log("start", PREFIX)
while True:
    try:
        for S in json.load(open("stages10.json")):
            n = S["name"]
            if not n.startswith(PREFIX) or step_of(n) < S["steps"]: continue
            if S.get("fam") == "tf" or S.get("script", "").startswith("train_teacher"):   # the fixed teacher: big model, GPU (a few minutes), sets t2 + p7 like teacher_v6
                f = f"runs/{n}/teacher_{n}.pt"; m = f"teacher_{n}"   # analyze_t2.py treats model names starting with "teacher" as big models (sets p7 + t2 only, like teacher_v6)
                if os.path.exists(f) and not os.path.exists(f"t2/preds/{m}__t2.npz"):
                    log("score teacher", n); rc = subprocess.call(["nice", "-n", "10", PY, "-I", "scripts/score_t2.py", m, "big", f, "t2", "p7"], env=dict(os.environ, HF_HUB_OFFLINE="1"), stdout=open(f"logs/t2_score_{m}.log", "a"), stderr=subprocess.STDOUT)
                    if rc == 0: subprocess.call(["nice", "-n", "10", PY, "-I", "scripts/analyze_t2.py", "X1", "F", "v10a", "teacher_v6", m], env=ENV, stdout=open(f"logs/t2_analyze_{m}.log", "w"), stderr=subprocess.STDOUT)
                    log("done teacher", n, "rc", rc)
                continue
            for sz in S.get("sizes", "3mb,5mb").split(","):
                m = n if sz == "3mb" else f"{n}_{sz}"; f = f"export/{n}/listener_v7_tiny_{sz}.onnx"
                if not os.path.exists(f) or not os.path.exists(f"{V7}/preds/calib_{n}_{sz}.json") or os.path.exists(f"t2/preds/{m}__cal.npz"): continue   # not evaluated yet, or already scored
                log("score", m); rc = subprocess.call(["nice", "-n", "10", PY, "-I", "scripts/score_t2.py", m, "onnx", f, "t2", "p7", "cal"], env=ENV, stdout=open(f"logs/t2_score_{m}.log", "a"), stderr=subprocess.STDOUT)
                if rc == 0: subprocess.call(["nice", "-n", "10", PY, "-I", "scripts/analyze_t2.py", "X1", "F", "v10a", "teacher_v6", m], env=ENV, stdout=open(f"logs/t2_analyze_{m}.log", "w"), stderr=subprocess.STDOUT)
                log("done", m, "rc", rc)
    except Exception as e: log("error", repr(e))
    time.sleep(300)

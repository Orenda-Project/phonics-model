"""Weekend stage generator for the listener queue (queue10.py imports it; pure functions, no side effects except reading files).
Called when a lane has no pending stage. Returns a NEW stage dict (never empty, never a repeat); queue10 appends it to stages10.json (the file keeps the whole history, every generated stage has "gen": "A"|"B").
Lane A: 3 MB students initialised from the current best 3 MB run (pick9 rule: calibrated T1c accept with wrong-accept <= 10%), lr in {1e-4, 2e-4, 4e-4}, new seed; every 4th stage is an averaged-checkpoint stage (no training, mean of the top-3 3 MB runs of the X1 lineage).
Lane B: bigger students (10/20 MB) continuing from the best bigger run (same pick rule); from scratch with a new seed only if no bigger run exists yet.
Every stage is exported to ONNX and scored on calibrated T1c by queue10.evaluate(); pick9.py globs export/* so it considers it."""
import os, json, glob, time
K = os.path.expanduser("~/kamal/phonics-model/round2"); V7 = K + "/listener_v7"; V9 = K + "/listener_v9"
LRS_A = ["1e-4", "2e-4", "4e-4"]; LRS_B = ["2e-4", "4e-4", "1e-4"]; STEPS_A = 3000; STEPS_B = 4000; SEED_A = 101; SEED_B = 201; AVG_EVERY = 4
def runs_dirs(n): return [f"{V9}/runs/{n}", f"{V7}/runs/{n}"]
def has_pt(n, sz): return any(os.path.exists(f"{d}/{sz}.pt") for d in runs_dirs(n))
def calib(n, sz):
    try: m = json.load(open(f"{V7}/preds/calib_{n}_{sz}.json"))["methods"]["M3"]["T1c_clean"]; return m["accept_correct"], m["wrong_accept_macro"]
    except Exception: return None
def scored(sizes, names):
    """[(accept, wrong, run, size)] for runs that have weights AND a calibration file."""
    out = []
    for n in names:
        for sz in sizes:
            c = calib(n, sz)
            if c and has_pt(n, sz): out.append((c[0], c[1], n, sz))
    return out
def all_runs(stages): return sorted(set(os.listdir(V9 + "/runs")) | set(os.listdir(V7 + "/runs")) | {s["name"] for s in stages})
def best_of(rows):
    ok = [r for r in rows if r[1] <= 0.10] or rows      # pick9 rule: wrong-accept <= 10%
    return max(ok, key=lambda r: (round(r[0], 3), -r[1])) if ok else None
def pick9_winner(sz):
    """run name of the pick9 winner (BEST_LISTENER.txt line '# winner: RUN SIZE ...') when it is of size sz and has weights, else None."""
    try:
        for l in open(V9 + "/BEST_LISTENER.txt"):
            if l.startswith("# winner:"):
                t = l.split(); return t[2] if t[3] == sz and has_pt(t[2], sz) else None
    except Exception: pass
    return None
def lineage(stages, root="X1"):
    """names whose init chain leads to root (an averaged stage joins when all its members are in)."""
    L = {root}; ch = True
    while ch:
        ch = False
        for s in stages:
            if s["name"] in L: continue
            if (s.get("init") and s["init"] in L) or (s.get("avg") and all(m in L for m in s["avg"])): L.add(s["name"]); ch = True
    return L
def key_train(s): return (s.get("init"), s.get("lr"), int(s.get("seed", 0)), s.get("steps"), s.get("sizes"))
def uniq_name(stages, prefix):
    names = {s["name"] for s in stages}; n = 1 + sum(1 for s in stages if s.get("gen"))
    while f"{prefix}{n}" in names: n += 1
    return f"{prefix}{n}"
def gen_A(stages):
    hist = [s for s in stages if s.get("gen") == "A"]; seen = {key_train(s) for s in hist if not s.get("avg")}; seen_avg = {tuple(s["avg"]) for s in hist if s.get("avg")}
    names = all_runs(stages)
    if len(hist) % AVG_EVERY == AVG_EVERY - 1:      # averaged-checkpoint stage: top-3 3 MB runs of the X1 lineage, no averaged stage as a member
        L = lineage(stages); isavg = {s["name"] for s in stages if s.get("avg")}
        top = sorted((r for r in scored(["3mb"], names) if r[2] in L and r[2] not in isavg and r[1] <= 0.10), key=lambda r: -r[0])[:3]
        mem = tuple(sorted(r[2] for r in top))
        if len(mem) >= 2 and mem not in seen_avg:
            return dict(name=uniq_name(stages, "lgavg"), script="avg10.py", list="all", init="", steps=1, lr="0", poswt=1.0, seed=0, sizes="3mb", avg=list(mem), gen="A")
    b = best_of(scored(["3mb"], names))
    init = pick9_winner("3mb") or (b[2] if b else "X1")   # the current best = pick9's winner (its tie-breaks), else the best calibrated T1c
    n_tr = sum(1 for s in hist if not s.get("avg")); seed = SEED_A + n_tr; lr = LRS_A[n_tr % len(LRS_A)]
    while True:
        c = dict(name=uniq_name(stages, "lg"), script="train_tiny9.py", list="all", init=init, steps=STEPS_A, lr=lr, poswt=1.0, seed=seed, sizes="3mb", gen="A")
        if key_train(c) not in seen: return c
        seed += 1
def gen_B(stages):
    hist = [s for s in stages if s.get("gen") == "B"]; seen = {key_train(s) for s in hist}; names = all_runs(stages)
    b = best_of(scored(["10mb", "20mb"], names))
    if b: init, sizes = b[2], b[3]
    else:   # nothing evaluated yet: continue the newest finished bigger run, or start from scratch with a new seed
        fin = [s for s in stages if s.get("lane") == "B" and has_pt(s["name"], "10mb") and has_pt(s["name"], "20mb")]
        init, sizes = (fin[-1]["name"], "10mb,20mb") if fin else ("", "10mb,20mb")
    n_tr = len(hist); seed = SEED_B + n_tr; lr = LRS_B[n_tr % len(LRS_B)] if init else "1e-3"; steps = STEPS_B if init else 8000
    while True:
        c = dict(name=uniq_name(stages, "lgB"), script="train_tiny9.py", list="all", init=init, steps=steps, lr=lr, poswt=1.0, seed=seed, lane="B", sizes=sizes, gen="B")
        if key_train(c) not in seen: return c
        seed += 1
def next_stage(lane, stages): return (gen_A if lane == "A" else gen_B)(stages)
if __name__ == "__main__":   # dry run: python3 gen10.py  -> prints what each lane would append next (nothing written)
    st = json.load(open(V9 + "/stages10.json"))
    for lane in ("A", "B", "A", "A", "A", "B"):
        c = next_stage(lane, st); print("would append, lane", lane, "->", json.dumps(c)); st.append(c)

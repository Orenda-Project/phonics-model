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
# ---- 12-19 broadened families (Kamal: genuinely different ideas, not only lr / seed). Every stage goes through queue10.evaluate() (ONNX + calibrated T1c + pick9) and t2_watch.py (T2) by its name prefix.
#  se  students with STRONGER hard negatives: bigger MUHMIX (same-voice 'muh') and AVMIX (cross-voice added vowel) shares, --hardneg = every negative clip is wrong by hard label only (no distillation toward a teacher that accepts 29-34% of them). Lane A, from the pick9 winner.
#  tf  FIX THE TEACHER: fine-tune the big v6 teacher with muh / added-vowel / letter-name negatives as class 47 (+ new verifier). ONE stage, lane B, big GPU/RAM peak (TEACHER_PEAK_GB), no student eval.
#  td  distil a 3 MB student from a FIXED teacher (tfN final.pt + verifier.pt), init = pick9 winner. Lane A, generated as soon as a tf stage has finished (TD_PER_TEACHER per teacher).
SE_SHARE = dict(PLMIX="0.08", CHILDMIX="0.05")
SE_GRID = [("0.15", "0.10", "2e-4"), ("0.20", "0.15", "2e-4"), ("0.25", "0.15", "1.5e-4"), ("0.25", "0.20", "1.5e-4"), ("0.20", "0.10", "3e-4")]          # (MUHMIX, AVMIX, lr)
TF_GRID = [dict(lr_enc="1.5e-5", muh="0.20", av="0.10", negw="1.5", kl="0.5"), dict(lr_enc="3e-5", muh="0.25", av="0.15", negw="2.0", kl="0.3"), dict(lr_enc="1e-5", muh="0.15", av="0.10", negw="1.5", kl="1.0"),
           dict(lr_enc="2e-5", muh="0.20", av="0.20", negw="2.5", kl="0.5")]
TD_LRS = ["2e-4", "3e-4", "1.5e-4"]; TD_PER_TEACHER = 3; TF_MAX = 4; TF_STEPS = 1500; TEACHER_PEAK_GB = 16; SEED_SE = 301; SEED_TD = 401; SEED_TF = 501
def teacher_ready(S):   # a tf stage that has finished training + verifier + package (queue10 never sees step.txt == steps before that)
    p = f"{V9}/runs/{S['name']}/step.txt"
    return os.path.exists(p) and int(open(p).read() or 0) >= S["steps"] and os.path.exists(f"{V9}/runs/{S['name']}/verifier.pt") and os.path.exists(f"{V9}/runs/{S['name']}/final.pt")
def mk_tf(stages):
    hist = [s for s in stages if s.get("fam") == "tf"]; n = len(hist); g = TF_GRID[n % len(TF_GRID)]
    return dict(name=f"tf{n + 1}", script="train_teacher11.py", list="all", init="c5_chk", steps=TF_STEPS, lr="0", poswt=1.0, seed=SEED_TF + n, lane="B", sizes="teacher", gen="B", fam="tf", no_eval=True, peak_gb=TEACHER_PEAK_GB,
                env=dict(SE_SHARE, MUHMIX=g["muh"], AVMIX=g["av"]), args=["--lr-enc", g["lr_enc"], "--negw", g["negw"], "--kl", g["kl"], "--bs", "32"])
def mk_td(stages, T):
    hist = [s for s in stages if s.get("fam") == "td" and s.get("teacher_name") == T["name"]]; n = len(hist); b = pick9_winner("3mb") or "X1"; k = sum(1 for s in stages if s.get("fam") == "td")
    return dict(name=f"td{k + 1}", script="train_tiny11.py", list="all", init=b, steps=3000, lr=TD_LRS[n % len(TD_LRS)], poswt=1.0, seed=SEED_TD + k, sizes="3mb", gen="A", fam="td", teacher_name=T["name"],
                teacher=f"../listener_v9/runs/{T['name']}/final.pt", verifier=f"../listener_v9/runs/{T['name']}/verifier.pt", env=dict(PLMIX="0.10", CHILDMIX="0.06", MUHMIX="0.10", AVMIX="0.05", AVCMIX=str(T.get("td_avcmix", "0"))))
def mk_se(stages):
    n = sum(1 for s in stages if s.get("fam") == "se"); mu, av, lr = SE_GRID[n % len(SE_GRID)]; b = pick9_winner("3mb") or "X1"
    return dict(name=f"se{n + 1}", script="train_tiny11.py", list="all", init=b, steps=3000, lr=lr, poswt=1.0, seed=SEED_SE + n, sizes="3mb", gen="A", fam="se", args=["--hardneg"], env=dict(SE_SHARE, MUHMIX=mu, AVMIX=av))
def gen_avg(stages):
    """averaged-checkpoint stage (CPU only): mean of the top-3 3 MB runs of the X1 lineage; None when fewer than 2 qualify or the same set was already averaged."""
    hist = [s for s in stages if s.get("gen") == "A"]; seen_avg = {tuple(s["avg"]) for s in hist if s.get("avg")}; names = all_runs(stages); L = lineage(stages); isavg = {s["name"] for s in stages if s.get("avg")}
    top = sorted((r for r in scored(["3mb"], names) if r[2] in L and r[2] not in isavg and r[1] <= 0.10), key=lambda r: -r[0])[:3]; mem = tuple(sorted(r[2] for r in top))
    if len(mem) >= 2 and mem not in seen_avg: return dict(name=uniq_name(stages, "lgavg"), script="avg10.py", list="all", init="", steps=1, lr="0", poswt=1.0, seed=0, sizes="3mb", avg=list(mem), gen="A")
    return None
def next_stage(lane, stages):
    if lane == "A":
        hist = [s for s in stages if s.get("gen") == "A"]
        for T in [s for s in stages if s.get("fam") == "tf" and teacher_ready(s) and not s.get("skip_td")]:   # skip_td: teacher known not to fix AV/SCHWA (12-19 diagnosis), do not distil from it   # a fixed teacher is ready: distil from it first
            if sum(1 for s in stages if s.get("fam") == "td" and s.get("teacher_name") == T["name"]) < TD_PER_TEACHER: return mk_td(stages, T)
        if hist and len(hist) % 5 == 4:
            c = gen_avg(stages)
            if c: return c                            # cheap CPU stage every 5th generated A stage (only when 2+ runs qualify)
        return mk_se(stages)
    if sum(1 for s in stages if s.get("fam") == "tf") < TF_MAX: return mk_tf(stages)
    return gen_B(stages)                              # teachers exhausted: old bigger-student stages (10/20 MB)
if __name__ == "__main__":   # dry run: python3 gen10.py  -> prints what each lane would append next (nothing written)
    st = json.load(open(V9 + "/stages10.json"))
    for lane in ("A", "B", "A", "A", "A", "B"):
        c = next_stage(lane, st); print("would append, lane", lane, "->", json.dumps(c)); st.append(c)

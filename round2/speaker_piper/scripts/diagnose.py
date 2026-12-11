"""STEP 1: measure round 1 (step 5500) against real clips and against its own training clips. venv-a, CPU only.
usage: diagnose.py OUTDIR"""
import json, os, sys, itertools, collections, numpy as np, onnxruntime as ort, soundfile as sf
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measures import *
R = os.path.expanduser("~/kamal/phonics-model"); D1 = f"{R}/round1"
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
sets = json.load(open("sets.json")); ids = json.load(open(f"{D1}/scripts/ids.json"))
syn_json = json.load(open(f"{D1}/synth/A/step5500/synth.json"))["scales"]
import csv
inv = {r["sid"]: r for r in csv.DictReader(open(f"{R}/inventory/en.tsv"), delimiter="\t")}
sess = ort.InferenceSession(f"{D1}/exports/A/step5500.onnx", providers=["CPUExecutionProvider"])
def synth(i, ns, ls, nw):
    return sess.run(None, {"input": np.array([i], dtype=np.int64), "input_lengths": np.array([len(i)], dtype=np.int64),
        "scales": np.array([ns, ls, nw], dtype=np.float32)})[0].squeeze().astype(np.float32)
VARS = {"r1_default_ls1": (0.667, None, 0.8), "r1_default_tgt": (0.667, "tgt", 0.8), "r1_low_ls1": (0.3, None, 0.3), "r1_vlow_ls1": (0.1, None, 0.1)}
NSEED = 5
res = collections.defaultdict(dict)    # res[set][sid] = {measure: mean}
raw = collections.defaultdict(lambda: collections.defaultdict(list))
mf = collections.defaultdict(lambda: collections.defaultdict(list))
def add(setname, sid, y):
    m = measure(y); raw[setname][sid].append(m); mf[setname][sid].append(mfcc_seq(y))
for sn, d in sets.items():
    for sid, ps in d.items():
        for p in ps: add(sn, sid, load(p))
seedvar = {}
for vn, (ns, lsm, nw) in VARS.items():
    for sid, i in ids.items():
        ls = 1.0 if lsm is None else syn_json[inv[sid]["class"]]
        ys = [synth(i, ns, ls, nw) for _ in range(NSEED)]
        for y in ys: add(vn, sid, y)
        ms = [mfcc_seq(y) for y in ys]
        pair = [mcd(a, b) for a, b in itertools.combinations(ms, 2)]
        durs = [measure(y)["dur"] for y in ys]
        seedvar[f"{vn}|{sid}"] = {"mcd_between_seeds": float(np.mean(pair)), "dur_std": float(np.std(durs)), "dur_mean": float(np.mean(durs))}
        if vn == "r1_low_ls1" or vn == "r1_default_tgt":
            sf.write(f"{OUT}/{vn}_{sid}.wav", ys[0], 22050)
def mean_dicts(L):
    keys = set().union(*[m.keys() for m in L]); o = {}
    for k in keys:
        v = [m[k] for m in L if isinstance(m.get(k), (int, float)) and m[k] == m[k]]
        if v: o[k] = float(np.mean(v))
    return o
summ = {sn: {sid: mean_dicts(L) for sid, L in d.items()} for sn, d in raw.items()}
# MCD vs target distribution (converted train clips) and vs real held-out
mcdres = {}
for sn in list(VARS) + ["real_val"]:
    for sid in ids:
        A = mf[sn][sid]; T = mf["train_converted"][sid]
        ref = T[: 8]
        mcdres[f"{sn}|{sid}"] = float(np.mean([mcd(a, t) for a in A for t in ref]))
for sid in ids:   # train LOO baseline: converted clips against other converted clips
    T = mf["train_converted"][sid]
    mcdres[f"train_loo|{sid}"] = float(np.mean([mcd(T[a], T[b]) for a in range(len(T)) for b in range(len(T)) if a != b])) if len(T) > 1 else float("nan")
json.dump({"summ": summ, "mcd": mcdres, "seedvar": seedvar}, open(f"{OUT}/diag.json", "w"), indent=1)
print("ok")

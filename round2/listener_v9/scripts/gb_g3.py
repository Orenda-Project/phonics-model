"""v2: detector features on the trimmed clip (critic flaw 4); adds the NN real-phone child set.  Score models on the frozen gate-3 set. Two threshold variants per model, both from the model's OWN calibration on validation-side data (never on this set):
  ship    = the packaged thresholds (preds/calib_NAME_3mb.json -> shipped_thresholds, S25 per-sound M3 at nominal x chosen by CV for 10% wrong accept, + its own phone/clean detector)  [PRIMARY: this is what ships]
  poolfit = gate3_ph.py's Pool.fit (x=0.10 on the p7 pool)                                                                                      [sensitivity]
python -I score_g3.py NAME=ONNX ...  ->  g3/GB_SCORES.tsv (gid, draw, model, pc, thr_ship, acc_ship, cond_ship, thr_pf, acc_pf)"""
import os, sys, pickle, json, numpy as np
sys.dont_write_bytecode = True
R = os.path.expanduser("~/kamal/phonics-model/round2"); V9 = R + "/listener_v9"; V7 = R + "/listener_v7"; T = V9 + "/t2"; sys.path.insert(0, V7 + "/export")
from listener_v4_features import prepare, trim
import onnxruntime as ort
exec(compile(open(V9 + "/scripts/gate3_ph.py").read().split("sets = {s:")[0], "gate3_ph_head", "exec"))   # Pool / wthr exactly as gate3_ph.py
SIDS = json.load(open(V7 + "/export/sids.json"))
rows = pickle.load(open(V9 + "/g3/g3_rows.pkl", "rb")) + pickle.load(open(V9 + "/g3/g3nnph_rows.pkl", "rb")); fn = V9 + "/g3/GB_SCORES.tsv"
sys.path.insert(0, R + "/listener_v4/scripts"); from evalsets import NEAR_KEYS
S2I = {s: i for i, s in enumerate(SIDS)}
def feat(x):   # as scorer.py _cond_features on the TRIMMED clip (what the app does)
    x = np.asarray(x, np.float32); x = x / (np.abs(x).max() + 1e-9); n = len(x) // 400; nf = 0.0
    if n >= 3: e = 10 * np.log10((x[:n * 400].reshape(n, 400) ** 2).mean(1) + 1e-12); nf = float(np.percentile(e, 10) - e.max())
    S = np.abs(np.fft.rfft(x)) ** 2; c = np.cumsum(S) / (S.sum() + 1e-12); return nf, float(np.searchsorted(c, 0.95) * 16000 / 2 / len(c))
out = open(fn, "a")
if (os.path.getsize(fn) == 0 if os.path.exists(fn) else True): out.write("\t".join(["gid","draw","model","kind","ask","pc","thr_ship","acc_ship"]) + "\n")
rng = np.random.default_rng(3)
for kv in sys.argv[1:]:
    name, path = kv.split("="); so = ort.SessionOptions(); so.intra_op_num_threads = 1; sess = ort.InferenceSession(path, so)
    cal = json.load(open(f"{V7}/preds/calib_{name}_3mb.json"))["shipped_thresholds"]; sx = cal["x"]["0.1"]; dw = np.array(cal["detector"]["w"])
    rng = np.random.default_rng(3)
    for r in rows:
        near = [S2I[x] for x in NEAR_KEYS.get(r["sound"], []) if x in S2I]; wa = int(near[rng.integers(len(near))]) if near else None
        for d in range(len(r["waves"])):
            nf, ro = feat(trim(r["waves"][d])); c1 = "phone" if 1 / (1 + np.exp(-(np.array([nf / 20.0, np.log(ro + 100) - 7.0, 1.0]) @ dw))) > 0.5 else "clean"
            for kind, ask in (("own", r["ask"]), ("near", wa)):
                if ask is None or (kind == "near" and r["part"] != "NNP"): continue
                pc = float(sess.run(None, {"logmel": prepare(r["waves"][d])[None, None], "sid": np.array([ask], np.int64)})[1][0]); t1 = sx["per_sound"][c1][SIDS[ask]]
                out.write("\t".join(str(v) for v in (r["gid"], d, name, kind, ask, f"{pc:.6f}", f"{t1:.6f}", int(pc >= t1))) + "\n")
    out.flush(); print(name, "done", flush=True)

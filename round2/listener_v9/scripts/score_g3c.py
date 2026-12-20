"""v2: detector features on the trimmed clip (critic flaw 4); adds the NN real-phone child set.  Score models on the frozen gate-3 set. Two threshold variants per model, both from the model's OWN calibration on validation-side data (never on this set):
  ship    = the packaged thresholds (preds/calib_NAME_3mb.json -> shipped_thresholds, S25 per-sound M3 at nominal x chosen by CV for 10% wrong accept, + its own phone/clean detector)  [PRIMARY: this is what ships]
  poolfit = gate3_ph.py's Pool.fit (x=0.10 on the p7 pool)                                                                                      [sensitivity]
python -I score_g3.py NAME=ONNX ...  ->  g3/G3_SCORES.tsv (gid, draw, model, pc, thr_ship, acc_ship, cond_ship, thr_pf, acc_pf)"""
import os, sys, pickle, json, numpy as np
sys.dont_write_bytecode = True
R = os.path.expanduser("~/kamal/phonics-model/round2"); V9 = R + "/listener_v9"; V7 = R + "/listener_v7"; T = V9 + "/t2"; sys.path.insert(0, V7 + "/export")
from listener_v4_features import prepare, trim
import onnxruntime as ort
exec(compile(open(V9 + "/scripts/gate3_ph.py").read().split("sets = {s:")[0], "gate3_ph_head", "exec"))   # Pool / wthr exactly as gate3_ph.py
SIDS = json.load(open(V7 + "/export/sids.json"))
rows = pickle.load(open(V9 + "/g3/g3_rows.pkl", "rb")) + pickle.load(open(V9 + "/g3/g3nnph_rows.pkl", "rb")); fn = V9 + "/g3/G3_SCORES_v3.tsv"
def feat(x):   # as scorer.py _cond_features on the TRIMMED clip (what the app does)
    x = np.asarray(x, np.float32); x = x / (np.abs(x).max() + 1e-9); n = len(x) // 400; nf = 0.0
    if n >= 3: e = 10 * np.log10((x[:n * 400].reshape(n, 400) ** 2).mean(1) + 1e-12); nf = float(np.percentile(e, 10) - e.max())
    S = np.abs(np.fft.rfft(x)) ** 2; c = np.cumsum(S) / (S.sum() + 1e-12); return nf, float(np.searchsorted(c, 0.95) * 16000 / 2 / len(c))
new = not os.path.exists(fn) or os.path.getsize(fn) == 0; out = open(fn, "a")
if new: out.write("gid\tdraw\tmodel\tpc\tthr_ship\tacc_ship\tcond_ship\tthr_pf\tacc_pf\tcond_pf\n")
for kv in sys.argv[1:]:
    name, path = kv.split("="); so = ort.SessionOptions(); so.intra_op_num_threads = 1; sess = ort.InferenceSession(path, so)
    cal = json.load(open(f"{V7}/preds/calib_{name}_3mb.json"))["shipped_thresholds"]; sx = cal["x"]["0.1"]; dw = np.array(cal["detector"]["w"])
    P = Pool(np.load(f"{T}/preds/{name}__p7.npz")["pc"][:, 0]); ts = P.fit()
    for r in rows:
        for d in range(len(r["waves"])):
            pc = float(sess.run(None, {"logmel": prepare(r["waves"][d])[None, None], "sid": np.array([r["ask"]], np.int64)})[1][0]); nf, ro = feat(trim(r["waves"][d]))
            c1 = "phone" if 1 / (1 + np.exp(-(np.array([nf / 20.0, np.log(ro + 100) - 7.0, 1.0]) @ dw))) > 0.5 else "clean"; t1 = sx["per_sound"][c1][SIDS[r["ask"]]]
            c2 = "phone" if P.is_phone(np.array([nf]), np.array([ro]))[0] else "clean"; t2 = ts[(c2, r["ask"])]
            out.write(f"{r['gid']}\t{d}\t{name}\t{pc:.6f}\t{t1:.6f}\t{int(pc >= t1)}\t{c1}\t{t2:.6f}\t{int(pc >= t2)}\t{c2}\n")
    out.flush(); print(name, "done", sx["nominal_x"], flush=True)

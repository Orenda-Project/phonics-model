"""agreement of each listener with the owner's ear on 188 speaker clips (round2/speaker_r4, verdict correct / close / wrong). TEST only, never trained on.
   thresholds = the validation-set thresholds of each model (preds/<name>.<mode>.metrics.json). python ear6.py"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib6 import *
import evalsets
rev = json.load(open(os.path.join(V6, "ear_review.json")))["rows"]; RAW = os.path.join(R2, "speaker_r4", "listen_raw")
waves = [prep(load16(os.path.join(RAW, r["model"], r["sid"] + ".wav"))) for r in rev]; sid = np.array([S2I[r["sid"]] for r in rev]); ver = np.array([r["verdict"] for r in rev])
sys.path.insert(0, os.path.join(V6, "export")); sys.path.insert(0, V4S)
res = {}
def thr(name, mode): return json.load(open(os.path.join(V6, "preds", f"{name}.{mode}.metrics.json")))["thr"]
from model import Listener
for name, ck in (("v4_big", "listener_v4/runs/r3_xlsr_s2heavy/final.pt"), ("v5_armD_big", "listener_v4/v5/runs/armD_voices_clean/final.pt"), ("v6_c3_classifier", "listener_v6/runs/c3_hil_r2_r3/final.pt"), ("v6_c5_classifier (+Chaski)", "listener_v6/runs/c5_chk/final.pt")):
    m = Listener("xlsr", pretrained=False, mask_p=0.0).cuda(); m.load_state_dict(torch.load(os.path.join(R2, ck), map_location="cpu")); m.eval(); P = evalsets.predict(m, waves)
    res[name] = (P[np.arange(len(sid)), sid], thr({"v4_big": "v4_big", "v5_armD_big": "v5_armD", "v6_c3_classifier": "c3_hil_r2_r3", "v6_c5_classifier (+Chaski)": "c5_chk"}[name], "p"), P[:, 47])
from scorer import load_scorer
from scorer import load_scorer
for nm, fn, mf in (("v6_c3_verifier (big)", "listener_v6_c3.pt", "ver_c3_hil_r2_r3"), ("v6_c5_verifier (+Chaski, big) = CHOSEN", "listener_v6.pt", "ver_c5_chk")):
    sc = load_scorer(os.path.join(V6, "export", fn), None, "cuda"); pcs = []
    with torch.no_grad():
        for w, k in zip(waves, sid): pcs.append(float(sc.verify(torch.tensor(w)[None].cuda(), torch.tensor([k]).cuda())[0]))
    res[nm] = (np.array(pcs), thr(mf, "pc"), None)
import onnxruntime as ort; from listener_v4_features import prepare
def onnx(path, has_sid):
    so = ort.SessionOptions(); so.intra_op_num_threads = 1; s = ort.InferenceSession(path, so); out = []
    for w, k in zip(waves, sid):
        x = prepare(w)[None, None]
        if has_sid: lp, pc = s.run(None, {"logmel": x, "sid": np.array([k], np.int64)}); out.append(float(pc[0]))
        else: out.append(float(np.exp(s.run(None, {"logmel": x})[0][0])[k]))
    return np.array(out)
res["v4_tiny 1MB"] = (onnx(os.path.join(V6, "export", "listener_v4_tiny.onnx"), False), thr("v4_tiny", "p"), None)
res["v5_tiny 3MB (verifier head)"] = (onnx(os.path.join(V6, "export", "listener_v5_tiny_3mb.onnx"), True), thr("v5_tiny3", "pc"), None)
for n in ("1mb", "3mb"):
    p = os.path.join(V6, "export", f"listener_v6_tiny_{n}.onnx")
    if os.path.exists(p) and os.path.exists(os.path.join(V6, "preds", f"v6_tiny_{n}.pc.metrics.json")): res[f"v6_tiny {n.upper()} (verifier head)"] = (onnx(p, True), thr(f"v6_tiny_{n}", "pc"), None)
def auc(s, a, b):
    x, y = s[a], s[b]; return float((x[:, None] > y[None]).mean() + .5 * (x[:, None] == y[None]).mean())
out = {}; HARD = {"stop-b", "stop-g", "stop-ck", "digraph-th-quiet", "cons-n", "digraph-ng", "long-oo", "digraph-sh", "cons-v", "cons-z", "digraph-zh", "cons-l"}; hard = np.array([r["sid"] in HARD for r in rev])
for n, (s, th, _) in res.items():
    d = {"AUC_correct_vs_wrong": auc(s, ver == "correct", ver == "wrong"), "AUC_correct_or_close_vs_wrong": auc(s, ver != "wrong", ver == "wrong")}
    for x in ("0.1", "0.05"):
        for v in ("correct", "close", "wrong"): d[f"accept_{v}@{x}"] = float((s[ver == v] > th[x]).mean())
        d[f"accept_wrong_on_12_hard_sounds@{x}"] = float((s[(ver == "wrong") & hard] > th[x]).mean())
    out[n] = d
out["_counts"] = {v: int((ver == v).sum()) for v in ("correct", "close", "wrong")}; out["_wrong_on_hard"] = int(((ver == "wrong") & hard).sum())
json.dump(out, open(os.path.join(V6, "preds", "ear_agreement.json"), "w"), indent=1)
print(out["_counts"], out["_wrong_on_hard"])
print("| listener | accept correct @10 | accept close @10 | accept WRONG @10 | accept WRONG @5 | accept wrong (12 hard sounds) @10 | AUC correct vs wrong | AUC correct+close vs wrong |\n|---|---|---|---|---|---|---|---|")
for n, d in out.items():
    if n.startswith("_"): continue
    f = lambda k: f"{d[k]*100:.0f}"
    print(f"| {n} | {f('accept_correct@0.1')} | {f('accept_close@0.1')} | {f('accept_wrong@0.1')} | {f('accept_wrong@0.05')} | {f('accept_wrong_on_12_hard_sounds@0.1')} | {d['AUC_correct_vs_wrong']:.2f} | {d['AUC_correct_or_close_vs_wrong']:.2f} |")

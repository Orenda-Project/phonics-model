"""v5 tiny listener (MACHINE) on the 13 real clips of r6 s2_real_voc (old tiny vocoder copy-synthesis) vs the same sounds through the p352 student and the real clips. python3 old_vs_new_cs.py EVDIR"""
import os, sys, json, numpy as np, soundfile as sf, librosa
sys.path.append("/tmp/claude-1000/s/305642130852/scratchpad/r7/lib"); import onnxruntime as ort
R = "/home/oye/Documents/free_work/phonics-model/round2"; LV = f"{R}/listener_v4/export/v5"; sys.path.insert(0, LV); from listener_v4_features import prepare
sids = json.load(open(f"{LV}/sids.json")); thr = json.load(open(f"{LV}/thresholds.json"))["3mb"]["verifier_p_correct_accept_above"]["0.10"]; ls = ort.InferenceSession(f"{LV}/listener_v5_tiny_3mb.onnx", providers=["CPUExecutionProvider"])
def listen(p, sid):
    y, sr = sf.read(p, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y; y16 = librosa.resample(y, orig_sr=sr, target_sr=16000); y16 = y16 / (np.abs(y16).max() + 1e-9) * 0.9; _, ix = librosa.effects.trim(y16, top_db=40); mg = int(0.05 * 16000); y16 = y16[max(0, ix[0] - mg):ix[1] + mg]
    lp, pc = ls.run(None, {"logmel": prepare(y16)[None, None], "sid": np.array([sids.index(sid)], dtype=np.int64)}); return int(np.argmax(lp[0][:47])) == sids.index(sid), float(pc[0]) > thr
EV = sys.argv[1]; d = f"{R}/speaker_r6/listen_raw/s2_real_voc"; out = {"old": [], "new": [], "real": []}
for f in sorted(os.listdir(d)):
    sid = f[:-4]; pre = "human" if os.path.exists(f"{R}/speaker_r4/listen_raw/human/{f}") else "readingcraft"
    out["old"].append(listen(f"{d}/{f}", sid)); out["new"].append(listen(f"{EV}/cs/{pre}_{f}", sid)); out["real"].append(listen(f"{R}/speaker_r4/listen_raw/{pre}/{f}", sid))
print({k: (len(v), round(float(np.mean([a for a, b in v])), 2), round(float(np.mean([b for a, b in v])), 2)) for k, v in out.items()})

"""Piper r4 recipe experiments for the sounds the owner marked wrong (b, g, th-quiet, n, ng, long-oo). CPU. Writes audio/piper_try/<variant>/<sid>.wav and res/clips_piper_try.jsonl (row = variant)
Variants change only the synthesis recipe (no retraining): id symbol, length scale multiplier, noise_w, low-pass (voice-bar shaping), output gate."""
import os, sys, json, numpy as np, onnxruntime as ort, soundfile as sf
from scipy.signal import butter, sosfilt
R = os.path.expanduser("~/kamal/phonics-model"); H = f"{R}/round2/speaker_r5"; PX = f"{R}/round2/speaker_piper/export"
sys.path.insert(0, PX); from r4gate import gate
rec = json.load(open(f"{PX}/recipe_r4.json")); sess = ort.InferenceSession(f"{PX}/piper_phonics_r2b_int8_r4.onnx", providers=["CPUExecutionProvider"])
def say(ids, ls, ns=0.0, nw=0.0, seed=0):
    np.random.seed(seed); return sess.run(None, {"input": np.array([ids], np.int64), "input_lengths": np.array([len(ids)], np.int64), "scales": np.array([ns, ls, nw], np.float32)})[0].squeeze()
def lp(y, fc, order=4): return sosfilt(butter(order, fc, "lowpass", fs=22050, output="sos"), y)
V = {}
SIDS = ["stop-b", "stop-g", "digraph-th-quiet", "cons-n", "digraph-ng", "long-oo", "stop-d", "short-oo", "schwa"]
def variants():
    for sid in SIDS:
        ids = rec["ids"][sid]; ls = rec["length_scale"][sid]; unv = sid in rec["unvoiced_fricative_sounds"]; ns, nw = (0.667, 0.3) if unv else (0.0, 0.0)
        yield "base", sid, gate(say(ids, ls, ns, nw))
        if sid in ("stop-b", "stop-g"):
            alt = list(ids); alt[2] = {"stop-b": 53, "stop-g": 154}[sid]; yield "altsym", sid, gate(say(alt, ls))
            for m in (0.5, 0.75, 1.5, 2.0): yield f"len{m}", sid, gate(say(ids, ls * m))
            for fc in (700, 1000, 1500): yield f"lp{fc}", sid, gate(lp(say(ids, ls), fc))
            yield "lp1000_len1.5", sid, gate(lp(say(ids, ls * 1.5), 1000))
            for nw_ in (0.3, 0.8): yield f"nw{nw_}", sid, gate(say(ids, ls, 0.3, nw_))
        if sid in ("cons-n", "digraph-ng"):
            for fc in (900, 1500): yield f"lp{fc}", sid, gate(lp(say(ids, ls), fc))
            for m in (0.7, 0.85): yield f"len{m}", sid, gate(say(ids, ls * m))
        if sid == "digraph-th-quiet":
            for m in (0.6, 0.8): yield f"len{m}", sid, gate(say(ids, ls * m, ns, nw))
            for fc in (5500, 7000): yield f"lp{fc}", sid, gate(lp(say(ids, ls, ns, nw), fc))
        if sid in ("long-oo", "short-oo", "schwa"):
            for m in (0.5, 0.7, 0.85): yield f"len{m}", sid, gate(say(ids, ls * m))
rows = []
for v, sid, y in variants():
    d = f"{H}/audio/piper_try/{v}"; os.makedirs(d, exist_ok=True); sf.write(f"{d}/{sid}.wav", y.astype(np.float32), 22050); rows.append({"row": "pt_" + v, "sid": sid, "path": f"{d}/{sid}.wav"})
open(f"{H}/res/clips_piper_try.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows)); print(len(rows))

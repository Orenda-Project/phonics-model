"""Piper r5 recipe with other noise settings. Round 5 used noise_scale 0.0 / noise_w 0.0 for every sound except the unvoiced fricatives (0.667 / 0.3): VITS without noise is deterministic and can buzz.
 python -I piper_r6.py TAG NOISE_SCALE NOISE_W [--model ONNX] [--recipe JSON] [--draws N]
Same ids, same length scales (r5 recipe incl. multipliers), same output gate. Stops (p b t d ck g j ch): up to N draws (default 8) until the round 4 stop gate passes
(burst rise >= 8 dB, voiced tail <= 100 ms for p t k ch / <= 160 ms for b d g j, active length 120-500 ms); the number of draws used is logged. Piper's noise is not seedable in ONNX, so a draw is not reproducible.
Writes audio/TAG/<sid>.wav, res/clips_TAG.jsonl, res/stopgate_TAG.json"""
import os, sys, json, numpy as np, onnxruntime as ort, soundfile as sf
R = os.path.expanduser("~/kamal/phonics-model"); H = f"{R}/round2/speaker_r6"; PX = f"{R}/round2/speaker_piper/export"
sys.path.insert(0, PX); sys.path.insert(0, f"{R}/round2/speaker_r4/scripts"); from r4gate import gate; import stopfeat
tag, ns, nw = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]); a = sys.argv
model = a[a.index("--model") + 1] if "--model" in a else f"{PX}/piper_phonics_r2b_int8_r4.onnx"; recipe = a[a.index("--recipe") + 1] if "--recipe" in a else f"{R}/round2/speaker_r5/piper/recipe_r5.json"; draws = int(a[a.index("--draws") + 1]) if "--draws" in a else 8  # --r5noise: unvoiced fricatives get 0.667/0.3 exactly as in round 5
rec = json.load(open(recipe)); R5N = "--r5noise" in a; sess = ort.InferenceSession(model, providers=["CPUExecutionProvider"]); STOPS = {"stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"}; VOICED_STOP = {"stop-b", "stop-d", "stop-g", "stop-j"}
def passes(y, sid):
    f = stopfeat.features(y, 22050)
    if f is None: return False
    return f["burst_rise"] >= 8 and f["tail_ms"] <= (160 if sid in VOICED_STOP else 100) and 120 <= f["dur"] <= 500
od = f"{H}/audio/{tag}"; os.makedirs(od, exist_ok=True); rows = []; log = {}
for sid, ids in rec["ids"].items():
    n1, w1 = (0.667, 0.3) if (R5N and sid in rec["unvoiced_fricative_sounds"]) else (ns, nw)
    for k in range(draws if sid in STOPS else 1):
        y = gate(sess.run(None, {"input": np.array([ids], np.int64), "input_lengths": np.array([len(ids)], np.int64), "scales": np.array([n1, rec["length_scale"][sid], w1], np.float32)})[0].squeeze(), 22050)
        if sid not in STOPS or passes(y, sid): break
    if sid in STOPS: log[sid] = {"draws": k + 1, "passed": bool(passes(y, sid))}
    sf.write(f"{od}/{sid}.wav", y, 22050); rows.append({"row": tag, "sid": sid, "path": f"{od}/{sid}.wav"})
open(f"{H}/res/clips_{tag}.jsonl", "w").writelines(json.dumps(r) + "\n" for r in rows); json.dump(log, open(f"{H}/res/stopgate_{tag}.json", "w")); print(tag, len(rows), log)

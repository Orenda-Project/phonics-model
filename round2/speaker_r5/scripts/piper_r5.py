"""Piper r5 = Piper r4 (same int8 weights, no retraining) + length multipliers found by the frozen listener on the sounds the owner marked wrong/too long:
 schwa x0.5, short-oo x0.5 (owner: too long; listener p short-oo 0.07 -> 0.76), th-quiet x0.6 (0.22 -> 0.49), n x0.7 (0.03 -> 0.20). b and g: NO recipe change helped (see RESULTS).
 python piper_r5.py  -> audio/piper_r5/<sid>.wav (+ _pad045 for stops) and res/clips_piper_r5.jsonl.   say_r5 usage is the same as say_r4 with recipe_r5.json."""
import os, sys, json, numpy as np, onnxruntime as ort, soundfile as sf
R = os.path.expanduser("~/kamal/phonics-model"); H = f"{R}/round2/speaker_r5"; PX = f"{R}/round2/speaker_piper/export"
sys.path.insert(0, PX); from r4gate import gate
rec = json.load(open(f"{PX}/recipe_r4.json")); sess = ort.InferenceSession(f"{PX}/piper_phonics_r2b_int8_r4.onnx", providers=["CPUExecutionProvider"])
MULT = {"schwa": 0.5, "short-oo": 0.5, "digraph-th-quiet": 0.6, "cons-n": 0.7}
json.dump({**rec, "length_scale": {k: v * MULT.get(k, 1.0) for k, v in rec["length_scale"].items()}, "note": rec["note"] + " | round 5: length multipliers " + json.dumps(MULT)}, open(f"{H}/piper/recipe_r5.json", "w"))
rows = []; od = f"{H}/audio/piper_r5"; os.makedirs(od, exist_ok=True)
for sid, ids in rec["ids"].items():
    unv = sid in rec["unvoiced_fricative_sounds"]; ns, nw = (0.667, 0.3) if unv else (0.0, 0.0); np.random.seed(0)
    y = gate(sess.run(None, {"input": np.array([ids], np.int64), "input_lengths": np.array([len(ids)], np.int64), "scales": np.array([ns, rec["length_scale"][sid] * MULT.get(sid, 1.0), nw], np.float32)})[0].squeeze(), 22050)
    sf.write(f"{od}/{sid}.wav", y, 22050); rows.append({"row": "piper_r5", "sid": sid, "path": f"{od}/{sid}.wav"})
    if sid in rec["stop_sounds"] and sid not in ("cons-w", "cons-y"):
        sf.write(f"{od}/{sid}_pad045.wav", np.pad(y, (0, max(0, int(0.45 * 22050) - len(y)))), 22050)
open(f"{H}/res/clips_piper_r5.jsonl", "w").write("".join(json.dumps(r) + "\n" for r in rows)); print(len(rows))

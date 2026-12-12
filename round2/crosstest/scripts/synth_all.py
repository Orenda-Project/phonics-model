"""Crosstest step 1 (run on spark, CPU). Builds ~/kamal/phonics-model/round2/crosstest/audio/<row>/<sid>.wav and clips.jsonl.
Rows:
  piper_r2b_int8  : REUSED existing wavs speaker_piper/out/r2b4000int8/seed0/<sid>_r2.wav (final delivered model + calm settings). A re-synthesis check of 6 sounds
                    with quant/r2b4000_int8c.onnx + settings_final.json is run here and must match the reused wavs.
  piper_r1_calm   : REUSED speaker_piper/out/r1base/seed0/<sid>_r2.wav (round 1 step 5500, fp32, calm per-class settings chosen by measurement, no retraining).
  tiny_<voice>    : NEW synthesis with round2/speaker_tiny/export/final3/tiny_speaker_fp16.onnx (the delivered file), method seedvc, length per sound = the length the Piper r2b
                    clip has (so both speakers get the same duration).
  tiny_alice_nat  : REUSED speaker_tiny/out/r3a/len1.0__<sid>.wav (Alice, length = mean real training clip of the sound; shorter stops). Sensitivity row only.
"""
import os, sys, json, shutil, numpy as np, onnxruntime as ort, soundfile as sf
R = os.path.expanduser("~/kamal/phonics-model"); CT = f"{R}/round2/crosstest"; SP = f"{R}/round2/speaker_piper"; ST = f"{R}/round2/speaker_tiny"
sids = json.load(open(f"{R}/round2/listener/sids.json"))
out = {}
def put(row, sid, src):
    d = f"{CT}/audio/{row}"; os.makedirs(d, exist_ok=True); shutil.copyfile(src, f"{d}/{sid}.wav"); out.setdefault(row, []).append(sid)
tab = json.load(open(f"{SP}/out/r2b4000int8/table.json"))
for s in sids:
    put("piper_r2b_int8", s, f"{SP}/out/r2b4000int8/seed0/{s}_r2.wav")
    put("piper_r1_calm", s, f"{SP}/out/r1base/seed0/{s}_r2.wav")
    put("tiny_alice_nat", s, f"{ST}/out/r3a/len1.0__{s}.wav")
# --- check: re-synthesise some sounds with the int8 model and the stored settings, compare with the reused wavs
ids = json.load(open(f"{SP}/scripts/ids2.json")); st = json.load(open(f"{SP}/out/r2b4000int8/settings_final.json"))
inv = {l.split("\t")[0]: l.split("\t")[3] for l in open(f"{R}/inventory/en.tsv").read().splitlines()[1:]}
UNV = {"cons-f", "cons-s", "digraph-sh", "digraph-th-quiet", "cons-h", "extra-x"}
sess = ort.InferenceSession(f"{SP}/quant/r2b4000_int8c.onnx", providers=["CPUExecutionProvider"])
chk = {}
for s in ["stop-d", "long-e", "short-a", "cons-m", "r-ar", "stop-ck"]:
    c = st["class"]["unvoiced_fric" if s in UNV else inv[s]]; np.random.seed(0)
    y = sess.run(None, {"input": np.array([ids[s]], np.int64), "input_lengths": np.array([len(ids[s])], np.int64), "scales": np.array([c["ns"], st["ls"][s], c["nw"]], np.float32)})[0].squeeze()
    z, sr = sf.read(f"{SP}/out/r2b4000int8/seed0/{s}_r2.wav", dtype="float32")
    n = min(len(y), len(z)); chk[s] = {"len_fresh": len(y), "len_reused": len(z), "max_abs_diff": float(np.abs(y[:n] - z[:n]).max())}
print("reuse check", json.dumps(chk)); json.dump(chk, open(f"{CT}/reuse_check.json", "w"), indent=1)
# --- tiny r3 (final3), several voices
meta = json.load(open(f"{ST}/export/final3/tiny_speaker_meta.json")); ts = ort.InferenceSession(f"{ST}/export/final3/tiny_speaker_fp16.onnx", providers=["CPUExecutionProvider"])
def say(sid, ms, voice, method="seedvc"):
    fr = 1 + round(ms / 1000 * meta["sample_rate"] / meta["hop"])
    return ts.run(None, {"sound_ids": np.array([[meta["sounds"].index(sid)]], np.int64), "frames": np.array([[fr]], np.int64), "voice": np.array([meta["voices"].index(voice)], np.int64), "method": np.array([meta["methods"].index(method)], np.int64)})[0][0]
for v in ["alice", "v01", "v03", "v08"]:
    for s in sids:
        y = say(s, tab[s]["m"]["dur"] * 1000, v); d = f"{CT}/audio/tiny_{v}"; os.makedirs(d, exist_ok=True); sf.write(f"{d}/{s}.wav", y, meta["sample_rate"]); out.setdefault(f"tiny_{v}", []).append(s)
rows = [{"row": r, "sid": s, "path": f"audio/{r}/{s}.wav"} for r, l in out.items() for s in l]
with open(f"{CT}/clips.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print({r: len(l) for r, l in out.items()}, "sample_rate", meta["sample_rate"], "hop", meta["hop"])

"""Diagnosis: stop features of real approved clips vs speakers. Run on spark with .venv-a. Writes diag/stops.jsonl"""
import os, sys, json, glob, numpy as np
sys.path.insert(0, os.path.dirname(__file__)); import stopfeat
R = os.path.expanduser("~/kamal/phonics-model"); D2 = f"{R}/round2"
STOPS = ["stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"]
rows = []
man = [json.loads(l) for l in open(f"{D2}/data/manifest.jsonl")]
for r in man:
    if r["sid"] in STOPS and r["kind"] == "real":
        lab = {"human_teacher": "real_teacher", "reference_course": "real_course"}.get(r["source_collection"], "real_web")
        if r["voice"].startswith("wh_"): lab = "real_web"
        elif r["voice"] == "rd_t001": lab = "real_teacher"
        elif r["voice"] == "rd_r001": lab = "real_course"
        rows.append((lab, r["sid"], r["voice"], f"{D2}/data/{r['path']}"))
    if r["sid"] in STOPS and r["kind"] == "converted" and r["voice"] == "alice" and r["method"] in ("seedvc", "seedvc_f0"):
        rows.append(("conv_alice_seedvc", r["sid"], r["voice"], f"{D2}/data/{r['path']}"))
for row in ["piper_r2b_int8", "piper_r1_calm", "tiny_alice", "tiny_alice_nat", "tiny_v01"]:
    for s in STOPS: rows.append((row, s, row, f"{D2}/crosstest/audio/{row}/{s}.wav"))
out = open(f"{D2}/speaker_r4/diag_stops.jsonl", "w")
for lab, s, v, p in rows:
    if not os.path.exists(p): continue
    y, sr = stopfeat.load(p); f = stopfeat.features(y, sr)
    if f is None: continue
    f.update(row=lab, sid=s, voice=v, path=p, total_ms=len(y) / sr * 1000, peak=float(np.abs(y).max()))
    out.write(json.dumps(f) + "\n")

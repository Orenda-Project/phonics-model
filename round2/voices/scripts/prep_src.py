"""Source clips for conversion: every REAL clip of round2/data/manifest.jsonl (315), padded 0.15 s each side at 44.1 kHz (the owner's run_vc.py rule).
Writes work/src44/<id with / -> __>.wav and work/sources.jsonl (id, sid, speaker, collection, accent, split role, restricted).  .venv-a"""
import os, json, numpy as np, soundfile as sf, librosa
R = os.path.expanduser("~/kamal/phonics-model"); V = R + "/round2/voices"; os.makedirs(V + "/work/src44", exist_ok=True)
rows = [json.loads(l) for l in open(R + "/round2/data/manifest.jsonl")]; items = json.load(open(R + "/round2/listener/splits.json"))["items"]
out = []
for r in rows:
    if r["kind"] != "real": continue
    p = R + "/" + r["origin_id"]
    y, sr = librosa.load(p, sr=44100, mono=True)
    name = r["id"].replace("/", "__")
    sf.write(f"{V}/work/src44/{name}.wav", np.concatenate([np.zeros(int(.15 * sr)), y, np.zeros(int(.15 * sr))]), sr)
    role = items[r["id"]]["role"]
    out.append({"src": r["id"], "name": name, "sid": r["sid"], "ipa": r["ipa"], "speaker": r["src_speaker"], "collection": r["source_collection"], "accent": r["accent"],
                "restricted": r.get("restricted"), "role": role, "split": "test" if role in ("T1", "T2") else "train", "src_path": r["path"], "src_dur": r["duration"], "origin": r["origin_id"]})
with open(V + "/work/sources.jsonl", "w") as f:
    for o in out: f.write(json.dumps(o) + "\n")
import collections; print(len(out), collections.Counter(o["split"] for o in out), collections.Counter(o["collection"] for o in out), len({o["sid"] for o in out}))

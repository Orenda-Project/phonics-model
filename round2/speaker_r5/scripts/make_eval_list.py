"""Evaluation clips = every real clip: 41 human teacher takes, 47 ReadingCraft, 227 website round 1 (ear-approved). T1 = 102 of the website clips, never trained on by any model.
-> res/eval_real.jsonl  (id, sid, grp human|rc|web, t1, path)"""
import os, json
R = os.path.expanduser("~/kamal/phonics-model"); D2 = f"{R}/round2"
roles = {k: v["role"] for k, v in json.load(open(f"{D2}/listener/splits.json"))["items"].items()}
out = []
for l in open(f"{D2}/data/manifest.jsonl"):
    r = json.loads(l)
    if r["kind"] != "real": continue
    grp = "human" if r["voice"] == "rd_t001" else ("rc" if r["voice"] == "rd_r001" else "web")
    out.append({"id": r["id"], "sid": r["sid"], "grp": grp, "t1": roles.get(r["id"]) == "T1", "path": f"{D2}/data/{r['path']}"})
os.makedirs(f"{R}/round2/speaker_r5/res", exist_ok=True)
with open(f"{R}/round2/speaker_r5/res/eval_real.jsonl", "w") as f:
    for o in out: f.write(json.dumps(o) + "\n")
import collections; print(len(out), collections.Counter(o["grp"] for o in out), sum(o["t1"] for o in out))

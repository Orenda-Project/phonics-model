"""List the clip sets for diagnosis. venv-a on spark. Writes sets.json: {set: {sid: [paths]}}"""
import json, os, glob, csv, collections
R = os.path.expanduser("~/kamal/phonics-model"); D1 = f"{R}/round1"
sets = collections.defaultdict(lambda: collections.defaultdict(list))
for l in open(f"{D1}/data/val.jsonl"):
    r = json.loads(l); sets["real_val"][r["sid"]].append(r["path"])
for l in open(f"{D1}/data/train_src.jsonl"):
    r = json.loads(l); sets["real_train_src"][r["sid"]].append(r["path"])
for l in open(f"{D1}/data/metadata_A.csv"):
    f, sid, _ = l.strip().split("|"); sets["train_converted"][sid].append(f"{D1}/data/wavs_A/{f}")
json.dump({k: dict(v) for k, v in sets.items()}, open("sets.json", "w"))
for k, v in sets.items(): print(k, sum(len(x) for x in v.values()), len(v))

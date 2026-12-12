"""items8 = items7g (round 4 acoustic training set) + the Chaski clips that survived the strict cut and the listener agreement, as one extra REAL voice 'chaski' (method none).
Only sounds the owner marked wrong or that are consonants in the set; max 40 clips per sound. spark, cwd speaker_tiny."""
import os, sys, json, pickle, numpy as np, soundfile as sf, collections
R = os.path.expanduser("~/kamal/phonics-model"); H = f"{R}/round2/speaker_r5"
d = pickle.load(open("data/items7g.pkl", "rb")); keep = json.load(open(f"{H}/res/chaski_keep_list.json")); n = collections.Counter()
if "chaski" not in d["voices"]: d["voices"] = list(d["voices"]) + ["chaski"]
for k in keep:
    if n[k["sid"]] >= 40: continue
    y, sr = sf.read(k["path"], dtype="float32"); n[k["sid"]] += 1
    d["items"].append({"id": "chaski/" + os.path.basename(k["path"]), "sid": k["sid"], "voice": "chaski", "kind": "real", "method": "none", "src": "chaski", "srcspk": "chaski", "coll": "chaski", "wav": y, "nm": {}, "nflags": 0, "flags": [], "cog_src": None, "cog_conv": None, "drop": None, "split": "train"})
pickle.dump(d, open("data/items8.pkl", "wb")); print(dict(n), len(d["voices"]))

"""Quality numbers for every training item (items6.pkl, split train). cwd = speaker_tiny. TORCH_HOME must be set. -> ../speaker_r4/quality_items.json"""
import sys, pickle, json, numpy as np
sys.path.insert(0, "../speaker_r4/scripts"); import quality
d = pickle.load(open("data/items6.pkl", "rb")); out = {}
for i in d["items"]:
    if i["split"] not in ("train", "take", "pair", "val"): continue
    y = i["wav"]
    if len(y) < 2205: continue
    fl, ed, hi, hn, h4 = quality.measure(y); out[i["id"]] = {"sid": i["sid"], "voice": i["voice"], "kind": i["kind"], "method": i["method"], "split": i["split"], "utmos": quality.utmos_of(y), "floor_db": fl, "edge_db": ed, "hiss_db": hi, "hnr": hn, "h4": h4, "r3": bool(i.get("r3"))}
json.dump(out, open("../speaker_r4/quality_items.json", "w")); print(len(out))

"""Clip sets for round 9 (spark .venv-a).  python -I mk_sets9.py
 real_human (teacher takes, 23), real_rc (ReadingCraft first takes, 46): same files as r8 (res/clips_*.jsonl there).
 chaski_test: Chaski clean clips from the listener registry split 'test' (speakers never used by the speaker trainings), flagged clips removed, at most 8 per sound, speakers never in the speaker trainings.
 web_val: web_readnaturally + web_jbdowse (listener 'test', speaker 'val'): never in any speaker/vocoder training."""
import os, json, collections
R = os.path.expanduser("~/kamal/phonics-model/round2"); H = f"{R}/speaker_r9/res"
def w(k, rows):
    open(f"{H}/clips_{k}.jsonl", "w").writelines(json.dumps(r) + "\n" for r in rows); print(k, len(rows))
for k in ("real_human", "real_rc"): w(k, [json.loads(l) for l in open(f"{R}/speaker_r8/res/clips_{k}.jsonl")])
reg = [json.loads(l) for l in open(f"{R}/listener_v6/registry6.jsonl")]; fl = json.load(open(f"{R}/listener_v6/chaski_flags.json"))
import pickle
tr = pickle.load(open(f"{R}/speaker_tiny/data/items8.pkl", "rb")); import re
trids = set()
for i in tr["items"]:
    if i["coll"] == "chaski":
        m = re.match(r"chaski/x62_(\d+)_x62_(\w+)_audio.wav", i["id"]); trids.add((m.group(1), m.group(2)) if m else i["id"])
trspk = {t[0] for t in trids if isinstance(t, tuple)}
cnt = collections.Counter(); rows = []; seen_overlap = 0
for r in reg:
    if r["src"] != "chaski" or r["split"] != "test": continue
    f = fl.get(r["id"]); 
    if f and f.get("simple"): continue
    key = r["id"].split("/")[-1]
    m = re.match(r"x62_chk_(\d+)_(\w+)", key)
    if m and (m.group(1) in trspk or (m.group(1), m.group(2)) in trids): seen_overlap += 1; continue
    if cnt[r["sid"]] >= 8: continue
    cnt[r["sid"]] += 1; rows.append({"row": "chaski_test", "sid": r["sid"], "path": r["path"], "spk": r["spk"]})
print("overlap skipped", seen_overlap); w("chaski_test", rows)
w("web_val", [{"row": "web_val", "sid": r["sid"], "path": r["path"]} for r in reg if r["src"] in ("web_readnaturally", "web_jbdowse") and r["split"] == "test"])

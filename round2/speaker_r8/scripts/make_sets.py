"""Build the clip sets for round 6 (spark, .venv-a, GPU).  python -I make_sets.py
Writes audio/<set>/<name>.wav and res/clips_<set>.jsonl (row, sid, path [, ref])
 real_human, real_rc     : the owner's reference clips (first take of each sound, human teacher / ReadingCraft; same files as on the round 4 and 5 pages)
 train_alice             : training clips the tiny model saw in the Alice voice (converted by Seed-VC; kind 'converted', split 'train')
 train_real              : all real training clips (human, ReadingCraft, web-harvest, Chaski; split 'train')
 cp_real_human, cp_real_rc : real clips through the r5-export vocoder alone (copy-synthesis: mel + F0 of the real clip -> vocoder)
 cp_train_alice          : training clips through the same vocoder alone
 r4_tiny, r4_piper, r4_oldtiny, r4_oldpiper : round 4 clips the owner reviewed (188 ear rows)
 t5, piper_r5            : round 5 clips (tiny export final5 = ac_v5a + vocQ1; Piper r5 recipe)
The 'typical' training clip of a sound = the Alice clip whose duration is closest to the median Alice clip duration of that sound."""
import os, sys, json, pickle, collections, numpy as np, soundfile as sf, torch, shutil
R = os.path.expanduser("~/kamal/phonics-model"); D2 = f"{R}/round2"; H6 = f"{D2}/speaker_r8"; ST = f"{D2}/speaker_tiny"; H5 = f"{D2}/speaker_r5"
sys.path.insert(0, ST); from common import *; from vocf0 import VocoderF0, f0_track
SRC = 22050
def W(set_, name, y): 
    d = f"{H6}/audio/{set_}"; os.makedirs(d, exist_ok=True); p = f"{d}/{name}.wav"; sf.write(p, np.asarray(y, np.float32), SRC); return p
rows = collections.defaultdict(list)
d = pickle.load(open(f"{ST}/data/items8.pkl", "rb")); items = d["items"]; sids = d["sids"]
# reference clips: same files as the previous pages
for k, src in (("real_human", "human"), ("real_rc", "readingcraft")):
    for s in sids:
        p = f"{D2}/speaker_r4/listen_raw/{src}/{s}.wav"
        if os.path.exists(p): y, sr = sf.read(p, dtype="float32"); rows[k].append({"row": k, "sid": s, "path": W(k, s, y.mean(1) if y.ndim > 1 else y)})
# training clips
alice = collections.defaultdict(list)
for it in items:
    if it["split"] != "train": continue
    nm = it["id"].replace("/", "__")
    if it["kind"] == "real": rows["train_real"].append({"row": "train_real", "sid": it["sid"], "voice": it["voice"], "path": W("train_real", nm, it["wav"])})
    elif it["voice"] == "alice": alice[it["sid"]].append(it)
typ = {}
for s, L in alice.items():
    pref = [i for i in L if i["method"] in ("seedvc", "seedvc_f0")]; L = pref or L
    med = np.median([len(i["wav"]) for i in L]); L2 = sorted(L, key=lambda i: abs(len(i["wav"]) - med)); typ[s] = L2[0]["id"]
    for i in L: rows["train_alice"].append({"row": "train_alice", "sid": s, "id": i["id"], "typical": i["id"] == typ[s], "path": W("train_alice", i["id"].replace("/", "__"), i["wav"])})
json.dump(typ, open(f"{H6}/res/typical_train_clip.json", "w"), indent=1)
# vocoder alone
dev = "cuda"; c = torch.load(f"{ST}/ck/vocQ1.pt", map_location=dev); G = VocoderF0(harm=c.get("harm", False)).to(dev); G.load_state_dict(c["voc"]); G.eval(); print("vocoder step", c.get("step")); mfe = MelFE().to(dev)
def through(y):
    y = pad256(y.astype(np.float32)); L = len(y)
    with torch.no_grad(): mel = mfe(torch.tensor(y)[None].to(dev)); f0 = f0_track(y, mel.shape[2])[None].to(dev); w = G(mel, f0)[0].cpu().numpy()
    return np.pad(w, (0, max(0, L - len(w))))[:L]
for src, dst in (("real_human", "cp_real_human"), ("real_rc", "cp_real_rc")):
    for r in rows[src]:
        y, _ = sf.read(r["path"], dtype="float32"); rows[dst].append({"row": dst, "sid": r["sid"], "path": W(dst, r["sid"], through(y)), "ref": r["path"]})
for r in rows["train_alice"]:
    if r["typical"]:
        y, _ = sf.read(r["path"], dtype="float32"); rows["cp_train_alice"].append({"row": "cp_train_alice", "sid": r["sid"], "path": W("cp_train_alice", r["sid"], through(y)), "ref": r["path"]})
# earlier rounds
for k, sub in (("r4_tiny", "new_tiny"), ("r4_piper", "new_piper"), ("r4_oldtiny", "old_tiny"), ("r4_oldpiper", "old_piper")):
    for s in sids: rows[k].append({"row": k, "sid": s, "path": f"{D2}/speaker_r4/listen_raw/{sub}/{s}.wav"})
for k, f in (("t5", f"{H5}/audio/t5/alice/%s.wav"), ("piper_r5", f"{H5}/audio/piper_r5/%s.wav")):
    for s in sids: rows[k].append({"row": k, "sid": s, "path": f % s})
for k, L in rows.items():
    L = [r for r in L if os.path.exists(r["path"])]
    with open(f"{H6}/res/clips_{k}.jsonl", "w") as f: f.writelines(json.dumps(r) + "\n" for r in L)
    print(k, len(L))

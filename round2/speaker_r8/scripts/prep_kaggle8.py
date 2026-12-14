"""Kaggle 'phoneme sound collection' (one human voice, owner heard them: real and correct; GPL-3.0 on Kaggle, origin unknown -> INTERNAL UNTIL LICENCE CHECKED).
Writes 22.05 kHz mono trimmed wavs to audio/kaggle_ph/<sid>.wav, res/clips_kaggle_ph.jsonl, and ck/items_kaggle.pkl (items in the items8 format, split train, coll kaggle_phoneme, kind real, voice/method = those of other real clips).  spark .venv-a"""
import os, json, pickle, glob, numpy as np, soundfile as sf, librosa, collections
R = os.path.expanduser("~/kamal/phonics-model"); H = f"{R}/round2/speaker_r8"; SRC = f"{R}/data/kaggle/phoneme-sound-collection/phoneme"
DROP = {"EY", "ZH"}   # duplicate audio of EH and Z (listener builder finding)
MAP = {"AE": "short-a", "EH": "short-e", "IH": "short-i", "AA": "short-o", "AH": "short-u", "UH": "short-oo", "EY": "long-a", "IY": "long-e", "AY": "long-i", "OW": "long-o", "UW": "long-oo", "AO": "aw-au", "OY": "oi-oy", "AW": "ow-ou", "ER": "r-er", "JH": "stop-j", "K": "stop-ck",
       "DH": "digraph-th-voiced", "TH": "digraph-th-quiet", "HH": "cons-h", "NG": "digraph-ng", "ZH": "digraph-zh", "B": "stop-b", "CH": "digraph-ch", "D": "stop-d", "F": "cons-f", "G": "stop-g", "L": "cons-l", "M": "cons-m", "N": "cons-n", "P": "stop-p", "R": "cons-r", "SH": "digraph-sh", "S": "cons-s", "T": "stop-t", "V": "cons-v", "W": "cons-w", "Y": "cons-y", "Z": "cons-z"}
d = pickle.load(open(f"{R}/round2/speaker_tiny/data/items8.pkl", "rb")); real = [i for i in d["items"] if i["kind"] == "real" and i["split"] == "train"]; vm = collections.Counter((i["voice"], i["method"]) for i in real).most_common(1)[0][0]; print("voice/method for real items", vm)
os.makedirs(f"{H}/audio/kaggle_ph", exist_ok=True); rows, items = [], []; tmpl = real[0]
for k, sid in MAP.items():
    if k in DROP: continue
    p = f"{SRC}/{k}.wav" if os.path.exists(f"{SRC}/{k}.wav") else f"{SRC}/{k}.mp3"
    y, sr = librosa.load(p, sr=22050, mono=True); _, ix = librosa.effects.trim(y, top_db=40); y = y[max(0, ix[0] - 1100):ix[1] + 1100]; y = (y / (np.abs(y).max() + 1e-9) * 0.7).astype(np.float32)
    out = f"{H}/audio/kaggle_ph/{sid}.wav"; sf.write(out, y, 22050); rows.append({"row": "kaggle_ph", "sid": sid, "path": out})
    it = dict(tmpl); it.update(id=f"kaggle_{k}", sid=sid, voice=vm[0], kind="real", method=vm[1], src=f"kaggle:{k}", coll="kaggle_phoneme", wav=y, split="train", drop=False); items.append(it)
open(f"{H}/res/clips_kaggle_ph.jsonl", "w").writelines(json.dumps(r) + "\n" for r in rows); pickle.dump(items, open(f"{H}/ck/items_kaggle.pkl", "wb")); print(len(rows), "clips", [round(len(i["wav"]) / 22050, 2) for i in items][:10])

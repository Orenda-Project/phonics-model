"""Real focus-sound clips (g, zh, ng, v, l, quiet th) from the web test set (jbdowse, readnaturally; never in any earlier training) as extra acoustic training targets. spark .venv-a.
 -> ck/items_webval9.pkl. After this, web_val is no longer held out for the JOINT models trained with --webval (the stage-1 vocoder vpub never saw it)."""
import os, json, pickle, numpy as np, soundfile as sf, librosa
R = os.path.expanduser("~/kamal/phonics-model/round2"); FOCUS = {"stop-g", "digraph-zh", "digraph-ng", "cons-v", "cons-l", "digraph-th-quiet"}
out = []
for r in map(json.loads, open(f"{R}/speaker_r9/res/clips_web_val.jsonl")):
    if r["sid"] not in FOCUS: continue
    y, sr = sf.read(r["path"], dtype="float32"); y = y.mean(1) if y.ndim > 1 else y; y = librosa.resample(y, orig_sr=sr, target_sr=22050) if sr != 22050 else y
    _, ix = librosa.effects.trim(y, top_db=40); mg = int(0.03 * 22050); y = y[max(0, ix[0] - mg):ix[1] + mg]; y = (y / (np.abs(y).max() + 1e-9) * 0.7).astype(np.float32)
    out.append({"id": "webval9_" + os.path.basename(r["path"]), "sid": r["sid"], "voice": "chaski", "kind": "real", "method": "none", "src": "webval", "srcspk": "chaski", "coll": "web_val_focus", "wav": y, "nm": {}, "nflags": 0, "flags": [], "cog_src": None, "cog_conv": None, "drop": False, "split": "train"})
pickle.dump(out, open(f"{R}/speaker_r9/ck/items_webval9.pkl", "wb")); import collections; print(len(out), collections.Counter(i["sid"] for i in out))

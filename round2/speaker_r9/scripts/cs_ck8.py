"""Copy-synthesis (real clip -> its mel + F0 -> vocoder inside a checkpoint 'G') for the clip sets kaggle_ph, real_human, real_rc. spark .venv-a.  python -I cs_ck8.py TAG CK    -> res/clips_cs_TAG_<set>.jsonl"""
import os, sys, json, numpy as np, soundfile as sf, torch, librosa
R = os.path.expanduser("~/kamal/phonics-model"); D2 = f"{R}/round2"; H8 = f"{D2}/speaker_r8"; ST = f"{D2}/speaker_tiny"
sys.path.insert(0, ST); sys.path.insert(0, f"{H8}/scripts"); sys.path.insert(0, f"{D2}/speaker_r7/pretrained/pylib_bigvgan"); sys.path.append(f"{D2}/speaker_r4/pylib_mpl")
from common import MelFE, pad256; from vocf0 import f0_track; from voc7 import GenS
tag, ckp = sys.argv[1], sys.argv[2]; dev = "cuda"; c = torch.load(ckp, map_location=dev, weights_only=False)
if c["c"] == "bigbase":
    sys.argv = ["x"]; import importlib.util; src = open(f"{H8}/scripts/bigb8.py").read(); ns = {}; exec(src, ns); G = ns["BigB"]().to(dev)
else: G = GenS(c["c"]).to(dev)
G.load_state_dict(c["G"]); G.eval(); mfe = MelFE().to(dev)
for st in ("kaggle_ph", "real_human", "real_rc"):
    src = f"{H8}/res/clips_{st}.jsonl" if os.path.exists(f"{H8}/res/clips_{st}.jsonl") else f"{D2}/speaker_r6/res/clips_{st}.jsonl"
    d = f"{H8}/audio/cs_{tag}_{st}"; os.makedirs(d, exist_ok=True); out = []
    for r in map(json.loads, open(src)):
        y, sr = sf.read(r["path"], dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
        if sr != 22050: y = librosa.resample(y, orig_sr=sr, target_sr=22050)
        L = len(y); y = pad256(y)
        with torch.no_grad(): mel = mfe(torch.tensor(y)[None].to(dev)); f0 = f0_track(y, mel.shape[2])[None].to(dev); w = G(mel, f0)[0, :L].float().cpu().numpy()
        p = f"{d}/{r['sid']}.wav"; sf.write(p, np.clip(w, -1, 1).astype(np.float32), 22050); out.append({"row": f"cs_{tag}_{st}", "sid": r["sid"], "path": p})
    open(f"{H8}/res/clips_cs_{tag}_{st}.jsonl", "w").writelines(json.dumps(o) + "\n" for o in out)
print(tag, "step", c.get("step"))

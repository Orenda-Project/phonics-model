"""Diagnostic only: pretrained Vocos mel-24kHz (13.5 M params, too big for us) on the human + ReadingCraft clips: copy-synthesis ceiling of a good mel vocoder. run on spark .venv-a"""
import os, sys, json, numpy as np, soundfile as sf, torch, librosa
sys.path.insert(0, os.path.expanduser("~/kamal/phonics-model/round2/speaker_r4/pylib_vocos"))
from vocos import Vocos
D2 = os.path.expanduser("~/kamal/phonics-model/round2"); v = Vocos.from_pretrained("charactr/vocos-mel-24khz").to("cuda").eval(); out = []
for r in map(json.loads, open(f"{D2}/speaker_r4/q_real.jsonl")):
    y, sr = sf.read(r["path"], dtype="float32"); y = y.mean(1) if y.ndim > 1 else y; y = librosa.resample(y, orig_sr=sr, target_sr=24000)
    with torch.no_grad(): w = v.decode(v.feature_extractor(torch.tensor(y)[None].to("cuda")))[0].cpu().numpy()
    w = librosa.resample(w, orig_sr=24000, target_sr=22050); nm = r["row"].replace("real_", "")
    d = f"{D2}/speaker_r4/copy_vocos/{nm}"; os.makedirs(d, exist_ok=True); p = f"{d}/{os.path.basename(r['path'])}"; sf.write(p, w, 22050); out.append({"row": f"copy_vocos_{nm}", "sid": r["sid"], "path": p})
open(f"{D2}/speaker_r4/q_copy_vocos.jsonl", "w").write("".join(json.dumps(o) + "\n" for o in out)); print(len(out))

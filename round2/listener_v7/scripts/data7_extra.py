"""convert the owner-approved phoneme collection (positives, train only) and the Hindi-speaker A-Z letter names (negatives, split by speaker) to 16 kHz wav + jsonl rows.
   run on spark from ~/kamal/phonics-model:  python -I round2/listener_v7/scripts/data7_extra.py"""
import os, sys, json, numpy as np, soundfile as sf
from scipy.signal import resample_poly
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from lib6 import LETTER2SID
sys.path.insert(0, os.path.expanduser("~/kamal/phonics-model/round2/listener_v4/scripts")); from v4lib import ARPA
ROOT = os.path.expanduser("~/kamal/phonics-model"); OUT = "round2/listener_v7/work/extra"; os.makedirs(os.path.join(ROOT, OUT, "pc"), exist_ok=True); os.makedirs(os.path.join(ROOT, OUT, "ln"), exist_ok=True)
def to16(p):
    y, sr = sf.read(p, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    from math import gcd
    g = gcd(16000, sr); return resample_poly(y, 16000 // g, sr // g).astype(np.float32)
D = os.path.join(ROOT, "data/kaggle/phoneme-sound-collection/phoneme"); reg = []; skipped = []
A2 = dict(ARPA); A2["UR"] = "R-ER"
for f in sorted(os.listdir(D)):
    n, ext = os.path.splitext(f)
    if n in ("A", "A-AH") or (n == "OW" and ext == ".mp3"): skipped.append(f); continue
    sid = "r-er" if n == "UR" else ARPA.get(n)
    if sid is None: skipped.append(f); continue
    y = to16(os.path.join(D, f)); y = y / (np.abs(y).max() + 1e-9) * 0.9; p = f"{OUT}/pc/{n}.wav"; sf.write(os.path.join(ROOT, p), y, 16000)
    reg.append(dict(id=f"pc/{n}", path=p, sid=sid, accept=[sid], spk="pcoll_1", src="phoneme_sound_collection", grp="adult", accent="?", split="train", arm="pcoll", dur=round(len(y) / 16000, 3)))
json.dump(skipped, open(os.path.join(ROOT, OUT, "pc_skipped.json"), "w"))
open(os.path.join(ROOT, "round2/listener_v7/work/registry7_extra.jsonl"), "w").write("".join(json.dumps(r) + "\n" for r in reg))
H = os.path.join(ROOT, "data/kaggle/hindi-a-z-and-digits1-74-multi-speaker-dataset/recorded_dataset"); SPLIT = {0: "train", 1: "train", 2: "train", 3: "val", 4: "test"}; neg = []
for s in range(5):
    for i, L in enumerate("abcdefghijklmnopqrstuvwxyz"):
        y = to16(os.path.join(H, f"speaker{s}", "%03d.wav" % (i + 1))); y = y / (np.abs(y).max() + 1e-9) * 0.9; p = f"{OUT}/ln/s{s}_{L}.wav"; sf.write(os.path.join(ROOT, p), y, 16000)
        neg.append(dict(id=f"ln_hi{s}_{L}", path=p, intended=LETTER2SID[L], spk=f"hi_s{s}", kind="letter_name_real", split=SPLIT[s]))
open(os.path.join(ROOT, "round2/listener_v7/work/neg7_extra.jsonl"), "w").write("".join(json.dumps(r) + "\n" for r in neg))
print("pcoll", len(reg), "skipped", skipped, "letter names", len(neg))

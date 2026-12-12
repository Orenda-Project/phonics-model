"""Build quality clip lists + copy-synthesis wavs. cwd = round2/speaker_tiny, .venv-a. usage: qclips.py VOC_CKPT TAG   -> speaker_r4/q_real.jsonl, q_copy_<TAG>.jsonl"""
import os, sys, json, numpy as np, soundfile as sf, torch, librosa
sys.path.insert(0, "."); from common import *; from vocf0 import VocoderF0, f0_track
R = os.path.expanduser("~/kamal/phonics-model"); D2 = f"{R}/round2"; voc_ck, tag = sys.argv[1], sys.argv[2]
man = [json.loads(l) for l in open(f"{D2}/data/manifest.jsonl")]
def rd(p):
    y, sr = sf.read(p, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    return librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y
MEL = len(sys.argv) > 3 and sys.argv[3] == "mel"
dev = "cuda"; ck = torch.load(voc_ck, map_location=dev); voc = (Vocoder() if MEL else VocoderF0(harm=ck.get("harm", False))).to(dev); voc.load_state_dict(ck["voc"]); voc.eval(); mfe = MelFE().to(dev)
real, copy = [], []
for r in man:
    if r["kind"] != "real" or r["voice"] not in ("rd_t001", "rd_r001"): continue
    nm = "human" if r["voice"] == "rd_t001" else "readingcraft"; p = f"{D2}/data/{r['path']}"
    real.append({"row": f"real_{nm}", "sid": r["sid"], "path": p})
    y = pad256(rd(p)); mel = mfe(torch.tensor(y)[None].to(dev)); f0 = f0_track(y, mel.shape[2])[None].to(dev)
    with torch.no_grad(): w = fit(voc(mel) if MEL else voc(mel, f0), len(y))[0].cpu().numpy()
    d = f"{D2}/speaker_r4/copy_{tag}/{nm}"; os.makedirs(d, exist_ok=True); q = f"{d}/{os.path.basename(p)}"; sf.write(q, w, SR); copy.append({"row": f"copy_{tag}_{nm}", "sid": r["sid"], "path": q})
for n, L in ((("q_real", real),) if tag == "vocH4" else ()) + (("q_copy_" + tag, copy),):
    with open(f"{D2}/speaker_r4/{n}.jsonl", "w") as f:
        for r in L: f.write(json.dumps(r) + "\n")
print(len(real), len(copy))

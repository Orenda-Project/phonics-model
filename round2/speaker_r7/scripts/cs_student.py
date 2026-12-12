"""Copy-synthesis of the real reference clips through a round 7 student vocoder (mel + F0 of the clip -> student). spark .venv-a
 python -I cs_student.py TAG ck/NAME.pt [--half] [--q8]    -> audio/cs_TAG_{real_human,real_rc}/, res/clips_cs_TAG_*.jsonl
 --half: weights rounded to fp16 (what the fp16 ONNX holds);  --q8: per-output-channel symmetric int8 round-trip of every conv weight (size = 1 byte per weight; simulation of weight-only int8)."""
import os, sys, json, argparse, numpy as np, soundfile as sf, torch, librosa
R = os.path.expanduser("~/kamal/phonics-model"); D2 = f"{R}/round2"; H7 = f"{D2}/speaker_r7"; ST = f"{D2}/speaker_tiny"
sys.path.insert(0, ST); sys.path.insert(0, f"{H7}/scripts"); from common import MelFE, pad256; from vocf0 import f0_track; from voc7 import GenS
ap = argparse.ArgumentParser(); ap.add_argument("tag"); ap.add_argument("ck"); ap.add_argument("--half", action="store_true"); ap.add_argument("--q8", action="store_true"); a = ap.parse_args(); dev = "cuda"
c = torch.load(a.ck if a.ck.startswith("/") else f"{H7}/{a.ck}", map_location=dev, weights_only=False); G = GenS(c["c"]).to(dev); G.load_state_dict(c["G"]); G.eval()
def q8(w): s = w.abs().amax(tuple(range(1, w.dim())), keepdim=True).clamp_min(1e-8) / 127; return (w / s).round().clamp(-127, 127) * s
with torch.no_grad():
    for p in G.parameters():
        if a.q8 and p.dim() > 1: p.copy_(q8(p))
        elif a.half: p.copy_(p.half().float())
mfe = MelFE().to(dev)
for st in ("real_human", "real_rc"):
    d = f"{H7}/audio/cs_{a.tag}_{st}"; os.makedirs(d, exist_ok=True); out = []
    for r in map(json.loads, open(f"{D2}/speaker_r6/res/clips_{st}.jsonl")):
        y, sr = sf.read(r["path"], dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
        if sr != 22050: y = librosa.resample(y, orig_sr=sr, target_sr=22050)
        L = len(y); y = pad256(y)
        with torch.no_grad(): mel = mfe(torch.tensor(y)[None].to(dev)); f0 = f0_track(y, mel.shape[2])[None].to(dev); w = G(mel, f0)[0, :L].cpu().numpy()
        p = f"{d}/{r['sid']}.wav"; sf.write(p, np.clip(w, -1, 1).astype(np.float32), 22050); out.append({"row": f"cs_{a.tag}_{st}", "sid": r["sid"], "path": p, "ref": r["path"]})
    with open(f"{H7}/res/clips_cs_{a.tag}_{st}.jsonl", "w") as f: f.writelines(json.dumps(o) + "\n" for o in out)
print(a.tag, "step", c.get("step"), "params", sum(p.numel() for p in G.parameters()))

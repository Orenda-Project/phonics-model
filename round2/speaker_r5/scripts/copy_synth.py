"""Copy-synthesis: real clip -> mel (+F0) -> candidate vocoder -> wav, for all 315 evaluation clips. Writes audio/cp_<name>/<n>.wav and res/clips_cp_<name>.jsonl.
 python -I copy_synth.py NAME [--ck ck/NAME.pt] [--r4 ../speaker_tiny/ck/vocQ1_s6k.pt] [--gl] [--hnm] [--real] [--only T1|all88]"""
import os, sys, json, argparse, numpy as np, soundfile as sf, torch, librosa
R = os.path.expanduser("~/kamal/phonics-model"); H = f"{R}/round2/speaker_r5"; ST = f"{R}/round2/speaker_tiny"
sys.path.insert(0, f"{H}/scripts"); from voc_lib import *; import nonneural
ap = argparse.ArgumentParser(); ap.add_argument("name"); ap.add_argument("--ck"); ap.add_argument("--r4"); ap.add_argument("--gl", action="store_true"); ap.add_argument("--hnm", action="store_true"); ap.add_argument("--real", action="store_true"); ap.add_argument("--ref80", action="store_true")
a = ap.parse_args(); dev = "cuda"
items = [json.loads(l) for l in open(f"{H}/res/eval_real.jsonl")]
def rd(p):
    y, sr = sf.read(p, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    return librosa.resample(y, orig_sr=sr, target_sr=SR) if sr != SR else y
G = None; nmel = 80
if a.ck:
    c = torch.load(a.ck if a.ck.startswith("/") else f"{H}/{a.ck}", map_location=dev); ar = c["args"]; nmel = ar["nmel"]
    kw = dict(D=ar["D"], I=ar["I"], L=ar["L"], harm=not ar["noharm"]) if ar["arch"] == "vocos" else {"ch0": ar["ch0"]}
    G = build(ar["arch"], nmel, **kw).to(dev); G.load_state_dict(c["G"]); G.eval(); print("params", count(G), "step", c["step"])
if a.r4:
    sys.path.insert(0, ST); from vocf0 import VocoderF0 as V4
    c = torch.load(a.r4, map_location=dev); G4 = V4(harm=c.get("harm", False)).to(dev); G4.load_state_dict(c["voc"]); G4.eval()
mfe = Mel(nmel).to(dev); name = f"cp_{a.name}"; od = f"{H}/audio/{name}"; os.makedirs(od, exist_ok=True); rows = []
for n, it in enumerate(items):
    y = pad256(rd(it["path"])); L = len(y)
    with torch.no_grad():
        if a.real: w = y
        elif a.gl or a.hnm:
            mel = Mel(80).to(dev)(torch.tensor(y)[None].to(dev))[0].cpu().numpy()
            if a.gl: w = nonneural.griffin_lim(mel)
            else:
                f = f0_track(y, mel.shape[1]).numpy(); w = nonneural.hnm(mel, 150.0 * np.exp(0.5 * f[0]), f[1], L)
        elif a.r4:
            mel = mfe(torch.tensor(y)[None].to(dev)); f0 = f0_track(y, mel.shape[2])[None].to(dev); w = G4(mel, f0)
            w = w[0].cpu().numpy()
        else:
            mel = mfe(torch.tensor(y)[None].to(dev)); f0 = f0_track(y, mel.shape[2])[None].to(dev); w = G(mel, f0)[0].cpu().numpy()
    w = np.asarray(w, np.float32); w = np.pad(w, (0, max(0, L - len(w))))[:L]
    p = f"{od}/{n:03d}.wav"; sf.write(p, w, SR); rows.append({"row": name, "id": it["id"], "sid": it["sid"], "grp": it["grp"], "t1": it["t1"], "path": p, "ref": it["path"]})
with open(f"{H}/res/clips_{name}.jsonl", "w") as f:
    for r in rows: f.write(json.dumps(r) + "\n")
print(name, len(rows))

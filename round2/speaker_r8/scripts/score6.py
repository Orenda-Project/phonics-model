"""Score clips with the frozen listener v6 (big, round2/listener_v6/export/listener_v6.pt). A MACHINE score, not the owner's ear.
 usage (spark): ~/kamal/sound-garden-listen/venv/bin/python -I score6.py clips.jsonl out.jsonl      rows need: row, sid, path
 out per clip: v6_p (p intended sound), v6_top1, v6_top1_p, v6_ver (verifier p(correct)), v6_ok (ver >= thr 0.10), v6_ok5 (ver >= thr 0.05)"""
import os, sys, json, numpy as np, torch, soundfile as sf, librosa
R = os.path.expanduser("~/kamal/phonics-model"); EX = f"{R}/round2/listener_v6/export"
sys.path.insert(0, EX); sys.dont_write_bytecode = True
from scorer import load_scorer
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = load_scorer(f"{EX}/listener_v6.pt", None, dev); sids = m.sids; thr = json.load(open(f"{EX}/thresholds.json"))["big_verifier"]
def prep(p):
    y, sr = sf.read(p, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    if sr != 16000: y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    y = y / (np.abs(y).max() + 1e-9) * 0.9
    _, ix = librosa.effects.trim(y, top_db=40); mg = int(0.05 * 16000); return y[max(0, ix[0] - mg):ix[1] + mg]
out = open(sys.argv[2], "w")
with torch.no_grad():
    for l in open(sys.argv[1]):
        r = json.loads(l); w = torch.tensor(prep(r["path"]))[None].to(dev); k = torch.tensor([sids.index(r["sid"])], device=dev)
        lp = m(w).exp()[0].cpu().numpy(); ver = float(m.verify(w, k)[0]); t = int(np.argmax(lp[:47]))
        out.write(json.dumps({"row": r["row"], "sid": r["sid"], "path": r["path"], "v6_p": float(lp[sids.index(r["sid"])]), "v6_top1": sids[t], "v6_top1_p": float(lp[t]), "v6_ver": ver, "v6_ok": ver >= thr["0.1"], "v6_ok5": ver >= thr["0.05"]}) + "\n")
out.close()

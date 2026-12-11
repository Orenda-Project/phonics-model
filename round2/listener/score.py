"""Round 2 listener v3: score clips.
   python score.py --clips DIR_or_manifest.jsonl [--model model_real_conv.pt] [--level 10|5] [--intended SID] [--out scores.jsonl]
DIR: wav/mp3 files named <sid>_*.wav (or pass --intended). manifest.jsonl: rows with `path` (relative to the manifest) and `sid`.
Per clip: top-3 sounds with probabilities, p(intended), p(not a clean sound), verdict = correct (p > t) / wrong (p < t_low) / not sure.
t comes from the model file (out-of-fold calibration: at most 10 or 5 percent of wrong clips accepted). Thresholds were tuned on small sets, see RESULTS.md."""
import os, sys, json, argparse
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, torch
import feats
from scorer import load_scorer
ap = argparse.ArgumentParser()
ap.add_argument("--clips", required=True); ap.add_argument("--model", default=os.path.join(HERE, "model_real_conv.pt"))
ap.add_argument("--level", type=int, default=10); ap.add_argument("--intended"); ap.add_argument("--out"); ap.add_argument("--hf-home", default=os.path.join(HERE, "hf_home"))
a = ap.parse_args()
m = load_scorer(a.model, a.hf_home, "cuda" if torch.cuda.is_available() else "cpu")
dev = next(m.parameters()).device
sids = m.sids
items = []
if os.path.isdir(a.clips):
    for f in sorted(os.listdir(a.clips)):
        if f.lower().endswith((".wav", ".mp3", ".flac", ".ogg")):
            stem = os.path.splitext(f)[0]
            c = [s for s in sids if stem == s or stem.startswith(s + "_") or stem.startswith(s + "-")]
            items.append((os.path.join(a.clips, f), a.intended or (max(c, key=len) if c else None)))
else:
    base = os.path.dirname(os.path.abspath(a.clips))
    for l in open(a.clips):
        r = json.loads(l); p = r["path"]; p = p if os.path.isabs(p) else os.path.join(base, p)
        items.append((p, a.intended or r.get("sid")))
t = m.t_honest.get(a.level / 100, m.t_honest.get(0.10)); tl = m.t_low
out = []
for p, sid in items:
    y = torch.tensor(feats.load16(p))[None].to(dev)
    with torch.no_grad():
        pr = m(y).exp()[0].cpu().numpy()
    top = np.argsort(-pr[:47])[:3]
    pi = float(pr[sids.index(sid)]) if sid in sids else None
    verdict = None if pi is None else ("correct" if pi > t else ("wrong" if pi < tl else "not sure"))
    out.append({"path": p, "intended": sid, "top3": [[sids[j], round(float(pr[j]), 3)] for j in top], "p_intended": pi, "p_not_a_clean_sound": round(float(pr[47]), 3), "verdict": verdict})
f = open(a.out, "w") if a.out else sys.stdout
for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")

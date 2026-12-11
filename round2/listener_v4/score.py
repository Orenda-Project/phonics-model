"""Round 2 listener v4: score clips.
   python score.py --clips DIR_or_manifest.jsonl [--model export/listener_v4.pt] [--level 10|5] [--intended SID] [--out scores.jsonl]
DIR: wav/mp3/flac/ogg named <sid>_*.wav (or pass --intended). manifest.jsonl: rows with `path` (relative to the manifest) and `sid`.
Per clip: top-3 sounds with probabilities, p(intended), p(not a clean sound), verdict = correct (p > t) / not sure.
t comes from the validation pool (accept at most 10 or 5 percent of wrong clips); see RESULTS.md for how well that held on the test sets."""
import os, sys, json, argparse
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "scripts"))
import numpy as np, torch
from scorer import load_scorer
ap = argparse.ArgumentParser()
ap.add_argument("--clips", required=True); ap.add_argument("--model", default=os.path.join(HERE, "export", "listener_v4.pt"))
ap.add_argument("--level", type=int, default=10); ap.add_argument("--intended"); ap.add_argument("--out")
a = ap.parse_args()
m = load_scorer(a.model, None, "cuda" if torch.cuda.is_available() else "cpu"); dev = next(m.parameters()).device; sids = m.sids
def load(path):
    import soundfile as sf, scipy.signal as ss
    from math import gcd
    y, sr = sf.read(path, dtype="float32", always_2d=True); y = y.mean(1)
    if sr != 16000: g = gcd(16000, sr); y = ss.resample_poly(y, 16000 // g, sr // g).astype(np.float32)
    y = y / (np.abs(y).max() + 1e-9) * 0.9; hop = 160; n = len(y) // hop
    if n > 2:   # trim silence: -40 dB from peak, 30 ms margin (same rule as training)
        e = 20 * np.log10(np.sqrt((y[:n * hop].reshape(n, hop) ** 2).mean(1)) + 1e-9); idx = np.where(e > e.max() - 40)[0]
        y = y[max(0, idx[0] * hop - 480): min(len(y), (idx[-1] + 1) * hop + 480)]
    return y[:32000]
items = []
if os.path.isdir(a.clips):
    for f in sorted(os.listdir(a.clips)):
        if f.lower().endswith((".wav", ".mp3", ".flac", ".ogg")):
            stem = os.path.splitext(f)[0]; c = [s for s in sids if stem == s or stem.startswith(s + "_") or stem.startswith(s + "-")]
            items.append((os.path.join(a.clips, f), a.intended or (max(c, key=len) if c else None)))
else:
    base = os.path.dirname(os.path.abspath(a.clips))
    for l in open(a.clips):
        r = json.loads(l); p = r["path"]; p = p if os.path.isabs(p) else os.path.join(base, p); items.append((p, a.intended or r.get("sid")))
t = m.t_honest.get(a.level / 100, m.t_honest.get(0.10, 0.5))
f = open(a.out, "w") if a.out else sys.stdout
for p, sid in items:
    with torch.no_grad(): pr = m(torch.tensor(load(p))[None].to(dev)).exp()[0].cpu().numpy()
    top = np.argsort(-pr[:47])[:3]; pi = float(pr[sids.index(sid)]) if sid in sids else None
    f.write(json.dumps({"path": p, "intended": sid, "top3": [[sids[j], round(float(pr[j]), 3)] for j in top], "p_intended": pi, "p_not_a_clean_sound": round(float(pr[47]), 3),
                        "verdict": None if pi is None else ("correct" if pi > t else "not sure")}, ensure_ascii=False) + "\n")

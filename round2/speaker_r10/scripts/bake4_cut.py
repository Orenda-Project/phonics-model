"""Idea (b), smarter than bake2's plain trim: cut at the vowel onset the recogniser sees in the CTC posteriors (xlsr or timit, threshold .3 / .5, 2 frames in a row, searched after 40% of the voiced span),
back off 1 frame (20 ms), 15 ms cosine fade; keep at least 70 ms. usage: bake4_cut.py SHORTLIST.jsonl OUT_ROWS.jsonl  (rows as bake4_feat.py; writes wavs to res/bake4/cuts/<sid>/ and rows with "wav")."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake4_lib import *
import soundfile as sf
rows = [json.loads(l) for l in open(sys.argv[1])]; J = Judge(); syn = {}; out = []
def render(r):
    if "wav" in r: y, sr = load_wav(r["wav"]); return y, sr
    k = (r["model"], r["voice"])
    if k not in syn:
        onx = f"{S}/exports/{r['model']}_fixnoise.onnx"
        if not os.path.exists(onx): onx = f"{S}/res/bake3/exports/{r['model']}_fixnoise.onnx"
        if not os.path.exists(onx): onx = f"{B4}/exports/{r['model']}_fixnoise.onnx"
        syn[k] = Synth(onx, r["voice"])
    return syn[k].render(r["sid"], r["T"], r["ns"], r["nw"], r["seed"]), 22050
for r in rows:
    y, sr = render(r); f0, f1 = J.span(y, sr); seen = set()
    for n in J.m:
        p = J.post(n, y, sr); pv = p[:, J.vtok[n]].sum(1)
        for thr in (0.3, 0.5):
            lo = f0 + int(0.4 * (f1 - f0)); idx = [f for f in range(lo, min(f1 + 1, len(pv) - 1)) if pv[f] > thr and pv[f + 1] > thr]
            if not idx: continue
            cut = int(((idx[0] - 1) * 320 - 3200) / 16000 * sr)
            if cut < int(0.07 * sr) or cut in seen: continue
            seen.add(cut); z = y[:cut].copy(); nf = int(0.015 * sr); z[-nf:] *= 0.5 * (1 + np.cos(np.linspace(0, np.pi, nf))); z = z / (np.abs(z).max() + 1e-9) * 0.9
            cid = f"CUT|{r['id']}|{n}|{thr}"; fn = f"{B4}/cuts/{r['sid']}/{abs(hash(cid)) % 10**10}.wav"; os.makedirs(os.path.dirname(fn), exist_ok=True); sf.write(fn, z, sr, subtype="PCM_16")
            out.append({"id": cid, "sid": r["sid"], "wav": fn, "src_id": r["id"], "cut_n": n, "cut_thr": thr})
open(sys.argv[2], "w").write("".join(json.dumps(o) + "\n" for o in out)); print("cut variants", len(out), "from", len(rows))

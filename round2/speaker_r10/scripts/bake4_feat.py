"""Score takes with the held-out recognisers. usage: bake4_feat.py ROWS.jsonl OUT_PREFIX
ROWS: one json per line, either {"id","sid","wav"} or {"id","sid","model","voice","T","ns","nw","seed"} (rendered from res/bake3|res exports, p228).
Writes OUT_PREFIX.npz (X) and OUT_PREFIX_meta.jsonl (row + tail numbers). Resumable per 200 rows (OUT_PREFIX.part*.npz)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake4_lib import *
import soundfile as sf
rows = [json.loads(l) for l in open(sys.argv[1])]; pre = sys.argv[2]; J = Judge(); syn = {}
def render(r):
    if "wav" in r: y, sr = load_wav(r["wav"]); return y, sr
    k = (r["model"], r["voice"])
    if k not in syn:
        onx = f"{S}/exports/{r['model']}_fixnoise.onnx"
        if not os.path.exists(onx): onx = f"{S}/res/bake3/exports/{r['model']}_fixnoise.onnx"
        if not os.path.exists(onx): onx = f"{B4}/exports/{r['model']}_fixnoise.onnx"
        syn[k] = Synth(onx, r["voice"])
    return syn[k].render(r["sid"], r["T"], r["ns"], r["nw"], r["seed"]), 22050
done = set(); X = []; M = []
for pf in sorted(glob.glob(pre + ".part*.npz")):
    d = np.load(pf); X.append(d["X"]); M += [json.loads(l) for l in open(pf.replace(".npz", ".jsonl"))]
done = {m["id"] for m in M}; buf, bm = [], []; ip = len(glob.glob(pre + ".part*.npz"))
def flush():
    global buf, bm, ip
    if not buf: return
    np.savez(f"{pre}.part{ip:04d}.npz", X=np.array(buf)); open(f"{pre}.part{ip:04d}.jsonl", "w").write("".join(json.dumps(m) + "\n" for m in bm)); X.append(np.array(buf)); M.extend(bm); buf, bm = [], []; ip += 1
for i, r in enumerate(rows):
    if r["id"] in done: continue
    y, sr = render(r); x, tl = vec(J, y, sr); buf.append(x); bm.append({**r, **tl})
    if len(buf) >= 200: flush(); print(i, len(rows), flush=True)
flush(); np.savez(pre + ".npz", X=np.concatenate(X)); open(pre + "_meta.jsonl", "w").write("".join(json.dumps(m) + "\n" for m in M)); print("DONE", len(M))

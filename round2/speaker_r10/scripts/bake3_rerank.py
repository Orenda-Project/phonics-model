"""Second selection stage for consonants: continuous vowel-tail measure from the phone recogniser's CTC posteriors (selection side, NOT the judge's tailvowel10 / WavLM).
vt = max over the last 35% of the voiced span (|y| > 2% of peak) of P(vowel token) summed from the frame posteriors. Lower = cleaner end. Also vm = mean of the same over the whole span.
usage: bake3_rerank.py TOPK [sid,sid,...]  -> appends res/bake3/pool/vt.jsonl rows {model,voice,sid,T,ns,nw,draw,vt,vm} for the TOPK best tf5 pool takes per sound (+ already scored ones skipped)."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake3_pick import *
topk = int(sys.argv[1]); only = sys.argv[2].split(",") if len(sys.argv) > 2 else list(EXP)
cr = Crit3(); vtok = [i for i, s in cr.inv.items() if any(c in V for c in s) and s not in ("<pad>", "<s>", "</s>", "<unk>")]
fn = f"{B3}/pool/vt.jsonl"; done = set()
if os.path.exists(fn):
    for l in open(fn): r = json.loads(l); done.add((r["model"], r["sid"], r["T"], r["ns"], r["nw"], r["draw"]))
def vt_of(y):
    y = y.astype("float32"); a = np.where(np.abs(y) > 0.02 * np.abs(y).max())[0]; y0, y1 = a[0], a[-1] + 1
    y16 = cr.r16(y); y16 = np.concatenate([np.zeros(3200, "float32"), y16, np.zeros(3200, "float32")]); y16 = (y16 - y16.mean()) / (y16.std() + 1e-7)
    with cr.torch.no_grad(): p = cr.torch.softmax(cr.pm(cr.torch.from_numpy(y16)[None].to(cr.dev)).logits[0].float(), -1).cpu().numpy()
    pv = p[:, vtok].sum(1); f0 = int((y0 / 22050 * 16000 + 3200) / 320); f1 = max(int((y1 / 22050 * 16000 + 3200) / 320), f0 + 2); seg = pv[f0:f1 + 1]
    return float(seg[int(len(seg) * 0.65):].max()), float(seg.mean())
rows = [r for r in load_pool() if r["src"] == "pool" and r["sid"] in only]
import collections; by = collections.defaultdict(list)
for r in rows: by[r["sid"]].append(r)
n = 0
for sid, L in by.items():
    L = sorted(L, key=lambda r: -r["t5"])[:topk]
    for r in L:
        k = (r["model"], r["sid"], r["T"], r["ns"], r["nw"], r["draw"])
        if k in done: continue
        vt, vm = vt_of(render(r)); open(fn, "a").write(json.dumps({"model": r["model"], "voice": r["voice"], "sid": sid, "T": r["T"], "ns": r["ns"], "nw": r["nw"], "draw": r["draw"], "vt": round(vt, 3), "vm": round(vm, 3)}) + "\n"); n += 1
    print(sid, len(L), flush=True)
cvf = f"{B3}/pool/current_vt.json"; cv = json.load(open(cvf)) if os.path.exists(cvf) else {}
for sid in only:
    if sid not in cv: y, _ = sf.read(f"{CUR}/best_clean/{sid}.wav", dtype="float32"); cv[sid] = vt_of(y)
json.dump(cv, open(cvf, "w")); print("DONE", n)

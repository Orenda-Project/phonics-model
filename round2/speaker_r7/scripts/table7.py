"""Round 7 master table (MACHINE numbers). rows = clip sets in res/clips_<set>.jsonl with res/s6_<set>.jsonl (listener v6) and res/f_<set>.jsonl (measures6).
 python -I table7.py set1 set2 ...   (spark .venv-a)
cols: n | v6 top-1 | v6 verifier ok | stops top-1 | mel L1 vs the real clip (our 80-mel, ln, active frames; only for rows that have 'ref') | meter P(robotic) | crest_f x real | fine_f x real
meter = round 6 'G' logistic meter (crest_f, dist_f0_std, h4) fitted on the owner's 188 round 4 ticks: a relative progress meter only."""
import sys, json, os, numpy as np, soundfile as sf, librosa, torch
R = os.path.expanduser("~/kamal/phonics-model/round2"); H7 = f"{R}/speaker_r7/res"; H6 = f"{R}/speaker_r6/res"; ST = {"stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"}
sys.path.insert(0, f"{R}/speaker_tiny"); from common import MelFE, pad256
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
def jl(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
def fl(k):
    for H in (H7, H6):
        if os.path.exists(f"{H}/f_{k}.jsonl"): return {r["sid"]: r for r in jl(f"{H}/f_{k}.jsonl")}
    return {}
REAL = {k: fl(k) for k in ("real_human", "real_rc")}
def realv(sid, m):
    v = [REAL[k][sid][m] for k in REAL if sid in REAL[k] and REAL[k][sid].get(m) is not None and np.isfinite(REAL[k][sid][m])]; return float(np.mean(v)) if v else np.nan
def feats(r, sid):
    g = lambda m: r.get(m) if r.get(m) is not None else np.nan
    f0r = realv(sid, "f0_std_c"); d = abs(np.log(g("f0_std_c") / f0r)) if np.isfinite(g("f0_std_c")) and np.isfinite(f0r) and g("f0_std_c") > 0 and f0r > 0 else np.nan
    return [g("crest_f"), d, g("h4")]
EAR = json.load(open(f"{H6}/speaker_r4_review_2026-12-12.json"))["rows"]; SET = {"old_piper": "r4_oldpiper", "new_piper": "r4_piper", "old_tiny": "r4_oldtiny", "new_tiny": "r4_tiny"}
X = np.array([feats(fl(SET[e["model"]])[e["sid"]], e["sid"]) for e in EAR], float); y = np.array([int("robotic" in e["faults"]) for e in EAR])
med = np.nanmedian(X, 0)
def mat(A): A = np.array(A, float); m = np.isnan(A); return np.hstack([np.where(m, med, A), m.astype(float)])
ss = StandardScaler().fit(mat(X)); lr = LogisticRegression(C=0.5, max_iter=500).fit(ss.transform(mat(X)), y)
dev = "cuda" if torch.cuda.is_available() else "cpu"; mfe = MelFE().to(dev)
def mel(p):
    w, sr = sf.read(p, dtype="float32"); w = w.mean(1) if w.ndim > 1 else w
    if sr != 22050: w = librosa.resample(w, orig_sr=sr, target_sr=22050)
    with torch.no_grad(): return mfe(torch.tensor(pad256(w))[None].to(dev))[0].cpu().numpy()
def mell1(a, b):
    A, B = mel(a), mel(b); n = min(A.shape[1], B.shape[1]); A, B = A[:, :n], B[:, :n]; lev = np.log(np.exp(B).sum(0) + 1e-9); act = lev > lev.max() - 3.45   # 30 dB in ln-amplitude
    return float(np.abs(A[:, act] - B[:, act]).mean())
def ratio(k, m):
    d = {}
    for sid, r in fl(k).items():
        v = r.get(m); rv = realv(sid, m)
        if v is not None and np.isfinite(v) and np.isfinite(rv) and rv > 0 and v > 0: d[sid] = v / rv
    return np.median(list(d.values())) if len(d) >= 6 else float("nan")
def row(k, label=None):
    s6 = jl(f"{H7}/s6_{k}.jsonl") or jl(f"{H6}/s6_{k}.jsonl")
    if not s6: return f"| {label or k} | missing |"
    cl = {r["sid"]: r for r in jl(f"{H7}/clips_{k}.jsonl") or jl(f"{H6}/clips_{k}.jsonl")}
    ml = [mell1(r["path"], cl[r["sid"]]["ref"]) for r in s6 if r["sid"] in cl and cl[r["sid"]].get("ref") and os.path.exists(r["path"])]
    f = fl(k); P = lr.predict_proba(ss.transform(mat([feats(r, sid) for sid, r in f.items()])))[:, 1] if f else [np.nan]
    st = [x for x in s6 if x["sid"] in ST]
    return (f"| {label or k} | {len(s6)} | {np.mean([x['v6_top1']==x['sid'] for x in s6]):.2f} | {np.mean([x['v6_ok'] for x in s6]):.2f} | {sum(x['v6_top1']==x['sid'] for x in st)}/{len(st)} | "
            f"{np.mean(ml) if ml else float('nan'):.3f} | {np.mean(P):.2f} | {ratio(k,'crest_f'):.2f} | {ratio(k,'fine_f'):.2f} |")
if __name__ == "__main__":
    print("| row | n | v6 top-1 | v6 ok | stops | mel L1 | meter | crest_f x real | fine_f x real |\n|---|---|---|---|---|---|---|---|---|")
    for a in sys.argv[1:]:
        k, _, lab = a.partition("="); print(row(k, lab or None))

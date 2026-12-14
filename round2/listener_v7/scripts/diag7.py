"""why does the big listener reject the owner-approved phoneme-collection clips?  per-clip table + single-change re-scoring.  python -I diag7.py   (spark, GPU small)"""
import os, sys, json, numpy as np, soundfile as sf, scipy.signal as ss, torch
sys.dont_write_bytecode = True
HERE = os.path.dirname(os.path.abspath(__file__)); V7 = os.path.dirname(HERE); R2 = os.path.dirname(V7); ROOT = os.path.dirname(R2)
sys.path.insert(0, os.path.join(R2, "listener_v4", "scripts")); sys.path.insert(0, os.path.join(R2, "listener_v6", "export"))
from scorer import load_scorer
import importlib.util as iu
sp = iu.spec_from_file_location("tiny_scorer", os.path.join(V7, "export", "scorer.py")); m = iu.module_from_spec(sp); sys.path.insert(0, os.path.join(V7, "export")); sp.loader.exec_module(m); TL = m.TinyListener
from data import prep
SIDS = json.load(open(os.path.join(V7, "export", "sids.json"))); TH = json.load(open(os.path.join(V7, "export", "thresholds.json")))["big"]; det = np.array(TH["detector"]["w"]); cfg = TH["x"]["0.1"]
sc = load_scorer(os.path.join(R2, "listener_v6", "export", "listener_v6.pt"), None, "cuda"); tiny = TL(os.path.join(V7, "export", "listener_v7_tiny_3mb.onnx"), size_key="3mb", target="0.1")
def big(w, s):
    k = SIDS.index(s)
    with torch.no_grad():
        f = sc.features(torch.tensor(w, dtype=torch.float32)[None].cuda()); lg = sc.head(f); q = torch.softmax(lg, -1)[0].cpu().numpy()
        p = float(torch.stack([torch.sigmoid(v(f, lg, torch.tensor([k]).cuda(), sc.mu, sc.sd)) for v in sc.vms]).mean())
    from listener_v4_features import trim
    c = "phone" if 1 / (1 + np.exp(-TL._cond_features(trim(w)) @ det)) > 0.5 else "clean"; t = cfg["per_sound"][c].get(s, cfg["global_by_condition"][c])
    return p, p >= t, [SIDS[i] for i in np.argsort(-q[:47])[:3]]
pc = [json.loads(l) for l in open(os.path.join(V7, "work", "registry7_extra.jsonl"))]; D = os.path.join(ROOT, "data/kaggle/phoneme-sound-collection/phoneme")
rows = []
for r in pc:
    n = r["id"][3:]; f = D + "/" + n + (".wav" if n == "OW" else ".mp3"); y, sr = sf.read(f, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    pk = float(np.abs(y).max()); rms = float(20 * np.log10(np.sqrt((y ** 2).mean()) + 1e-9)); e = 20 * np.log10(np.sqrt((y[:len(y) // 480 * 480].reshape(-1, 480) ** 2).mean(1)) + 1e-9); act = np.where(e > e.max() - 40)[0]
    lead = act[0] * 480 / sr; trail = (len(e) - 1 - act[-1]) * 480 / sr; S = np.abs(np.fft.rfft(y)) ** 2; c = np.cumsum(S) / S.sum(); bw = float(np.searchsorted(c, 0.99) * sr / 2 / len(c))
    w = sf.read(os.path.join(ROOT, r["path"]) if not r["path"].startswith("/") else r["path"], dtype="float32")[0]
    rows.append(dict(id=n, sid=r["sid"], sr=sr, dur=len(y) / sr, peak=pk, rms_db=rms, lead=lead, trail=trail, bw99=bw, w=w, trimmed=len(prep(w)) / 16000))
def variants(w):
    p = prep(w); v = {"raw16k_no_prep (my first harness)": w, "prep (trim -40dB, peak .9, cap 2s)": p}
    v["prep + cut to 0.6 s around loudest"] = p[max(0, int(np.argmax(np.convolve(p ** 2, np.ones(1600), "same")) - 4800)): int(np.argmax(np.convolve(p ** 2, np.ones(1600), "same")) + 4800)]
    v["prep + first 0.8 s"] = p[:12800]; v["prep + loudness x0.3"] = prep(w * 0.3)
    v["prep + lowpass 4k"] = prep(ss.sosfilt(ss.butter(6, 4000, "lp", fs=16000, output="sos"), w).astype(np.float32)); return v
tab = []; agg = {}; aggt = {}
for r in rows:
    vs = variants(r["w"]); res = {}
    for k, x in vs.items(): p, a, t3 = big(x, r["sid"]); res[k] = (p, a, t3); agg.setdefault(k, [0, 0]); agg[k][0] += a; agg[k][1] += t3[0] == r["sid"]
    r["res"] = res; r["tiny"] = tiny.judge(r["w"], r["sid"])
    ak = "tiny3mb (own prepare)"; aggt.setdefault(ak, [0, 0]); aggt[ak][0] += r["tiny"]["verdict"] == "correct"; aggt[ak][1] += r["tiny"]["top3"][0] == r["sid"]
print("| clip | sound | orig sr | dur s | trimmed s | peak | RMS dB | lead s | trail s | 99% bw Hz | big top3 (prep) | p(correct) prep | tiny top3 |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|")
k1 = "prep (trim -40dB, peak .9, cap 2s)"
for r in rows: print(f"| {r['id']} | {r['sid']} | {r['sr']} | {r['dur']:.2f} | {r['trimmed']:.2f} | {r['peak']:.2f} | {r['rms_db']:.0f} | {r['lead']:.2f} | {r['trail']:.2f} | {r['bw99']:.0f} | {','.join(r['res'][k1][2])} | {r['res'][k1][0]:.2f} | {','.join(r['tiny']['top3'])} |")
print("\n| big variant (40 clips) | accepted | top-1 correct |\n|---|---|---|")
for k, (a, t) in agg.items(): print(f"| {k} | {a} | {t} |")
print("| tiny 3mb own prepare | %d | %d |" % tuple(aggt["tiny3mb (own prepare)"]))
# correlations with accept (prep)
acc = np.array([r["res"][k1][1] for r in rows], float); pcs = np.array([r["res"][k1][0] for r in rows])
for nm in ("dur", "trimmed", "rms_db", "lead", "trail", "bw99"): print("corr p(correct) vs", nm, round(float(np.corrcoef(pcs, [r[nm] for r in rows])[0, 1]), 2))
cls = {"stop": ("stop-", "digraph-ch"), "vowel": ("short-", "long-", "aw", "oi", "ow", "r-")}
for nm, pre in cls.items():
    idx = [i for i, r in enumerate(rows) if r["sid"].startswith(pre)]; print(nm, len(idx), "accepted", int(acc[idx].sum()))

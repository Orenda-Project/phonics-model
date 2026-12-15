"""Blunt critic for isolated-sound clips: model vs the human reference of the SAME sound. Knows nothing about training effort, never praises.
usage (.venv-a, spark): critic10.py MODEL_DIR REF_DIR TAG [--ref-s6 FILE]
  MODEL_DIR: <sid>.wav for the 47 sounds + s6.jsonl (score10.sh output, speaker NOT used for tuning). REF_DIR: <sid>.wav human references (page_r9b/ref).
Outputs res/critic_<TAG>.tsv (per-sound table) and prints: per-class fault table, calibration if r9 dirs given, and the SINGLE biggest gap.
Metrics are model/reference RATIOS (no score out of ten): hnr, spectral flatness, >6 kHz share, duration, f0 flatness; faults: buzzy, too short, cut off, added vowel, noise; correctness: v6 verifier (0.380 recalibrated and 0.698 old), Whisper is done separately for words (score10 / words10). MOS: UTMOS22 if loadable."""
import os, sys, json, glob, numpy as np, soundfile as sf, librosa, collections
D = sys.argv[1]; REF = sys.argv[2]; TAG = sys.argv[3]
CLS = {}
for s in "stop-p stop-b stop-t stop-d stop-ck stop-g stop-j digraph-ch".split(): CLS[s] = "stop"
for s in "cons-f cons-s digraph-sh digraph-th-quiet cons-h extra-x".split(): CLS[s] = "unvoiced_fric"
for s in "cons-v cons-z digraph-zh digraph-th-voiced".split(): CLS[s] = "voiced_fric"
for s in "cons-m cons-n digraph-ng cons-l cons-r cons-w cons-y extra-qu".split(): CLS[s] = "nasal_liquid_glide"
EAR_OK = set("stop-b stop-t stop-d stop-j digraph-ch cons-y extra-x cons-m cons-n short-a short-e short-i short-o short-u short-oo long-a long-e long-i long-o long-oo aw-au oi-oy ow-ou r-ar r-or r-er r-ear schwa r-ure".split())
def load(p):
    y, sr = sf.read(p, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    return librosa.resample(y, orig_sr=sr, target_sr=22050) if sr != 22050 else y
def feats(y):
    sr = 22050; pk = np.abs(y).max() + 1e-9; y = y / pk; act = np.where(np.abs(y) > 0.02)[0]
    if len(act) < 400: return None
    a0, a1 = act[0], act[-1]; z = y[a0:a1 + 1]; f = {"dur": len(z) / sr}
    f0, vf, vp = librosa.pyin(z, fmin=70, fmax=500, sr=sr, frame_length=1024, hop_length=256); v = ~np.isnan(f0)
    f["voiced"] = float(v.mean())
    # normalized autocorrelation at the f0 lag as harmonicity -> hnr
    hn = []
    for i in np.where(v)[0]:
        s0 = i * 256; seg = z[s0:s0 + 1024]
        if len(seg) < 1024: continue
        lag = int(sr / f0[i]); r = np.dot(seg[:-lag], seg[lag:]) / (np.sqrt(np.dot(seg[:-lag], seg[:-lag]) * np.dot(seg[lag:], seg[lag:])) + 1e-9); r = np.clip(r, 0.01, 0.99); hn.append(10 * np.log10(r / (1 - r)))
    f["hnr"] = float(np.mean(hn)) if hn else -10.0
    S = np.abs(librosa.stft(z, n_fft=1024, hop_length=256)) ** 2; P = S.sum(1); fr = librosa.fft_frequencies(sr=sr, n_fft=1024)
    f["hi6"] = float(P[fr >= 6000].sum() / (P.sum() + 1e-12)); f["flat"] = float(librosa.feature.spectral_flatness(S=np.sqrt(S)).mean())
    lf = np.log2(f0[v]) * 12 if v.sum() > 4 else None; f["f0std"] = float(lf.std()) if lf is not None else 0.0; f["f0jit"] = float(np.abs(np.diff(lf)).mean()) if lf is not None else 0.0
    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]; db = 20 * np.log10(rms + 1e-6)
    f["floor_db"] = float(np.percentile(db, 10) - db.max()); n = len(z); e = lambda s: float(np.sqrt((s ** 2).mean()) + 1e-9)
    f["tail_db"] = 20 * np.log10(e(z[-int(.03 * sr):]) / e(z)); f["head_db"] = 20 * np.log10(e(z[:int(.03 * sr)]) / e(z))
    f["late_voiced"] = float(v[int(len(v) * 0.6):].mean()) if len(v) > 5 else 0.0
    return f
try:
    import torch; mos = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True); mos.eval()
    def MOS(y): 
        with torch.no_grad(): return float(mos(torch.tensor(librosa.resample(y, orig_sr=22050, target_sr=16000))[None], 16000))
except Exception as e: MOS = None; print("MOS predictor not loaded:", repr(e)[:80])
s6 = {json.loads(l)["sid"]: json.loads(l)["v6_ver"] for l in open(f"{D}/s6.jsonl")} if os.path.exists(f"{D}/s6.jsonl") else {}
rs6 = {}
rf = [a for a in sys.argv if a.startswith("--ref-s6=")]
if rf and os.path.exists(rf[0][9:]): rs6 = {json.loads(l)["sid"]: json.loads(l)["v6_ver"] for l in open(rf[0][9:])}
rows = []
for sid, c in CLS.items(): pass
sids = sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{D}/*.wav"))
for sid in sids:
    if not os.path.exists(f"{REF}/{sid}.wav"): continue
    ym, yr = load(f"{D}/{sid}.wav"), load(f"{REF}/{sid}.wav"); fm, fr_ = feats(ym), feats(yr)
    if fm is None or fr_ is None: continue
    cl = CLS.get(sid, "vowel"); fl = []
    if fm["dur"] < 0.6 * fr_["dur"]: fl.append("too short")
    if cl in ("stop", "unvoiced_fric") and fm["voiced"] - fr_["voiced"] > 0.3: fl.append("buzzy")
    if cl == "voiced_fric" and fm["hnr"] > fr_["hnr"] + 8 and fm["hi6"] < 0.5 * fr_["hi6"]: fl.append("buzzy")
    if fm["tail_db"] > -12 or fm["head_db"] > -6: fl.append("cut off")
    if cl in ("stop", "unvoiced_fric", "voiced_fric") and fm["late_voiced"] > 0.6 and fr_["late_voiced"] < 0.3: fl.append("added vowel")
    if fm["floor_db"] > fr_["floor_db"] + 12: fl.append("noise")
    if cl in ("vowel", "nasal_liquid_glide") and fm["f0std"] < 0.5 * max(fr_["f0std"], 0.3) and fm["f0jit"] < 0.5 * fr_["f0jit"]: fl.append("robotic (flat f0)")
    if cl in ("unvoiced_fric", "voiced_fric") and fm["hi6"] < 0.4 * fr_["hi6"]: fl.append("robotic (dull hiss)")
    if cl in ("vowel", "nasal_liquid_glide", "voiced_fric") and fm["hnr"] < fr_["hnr"] - 6: fl.append("robotic (low hnr)")
    v = s6.get(sid, np.nan)
    if v == v and v < 0.38: fl.append("wrong sound")
    rows.append(dict(sid=sid, cls=cl, v6=v, v6ref=rs6.get(sid, np.nan), dur_r=fm["dur"] / fr_["dur"], hnr_d=fm["hnr"] - fr_["hnr"], flat_r=fm["flat"] / (fr_["flat"] + 1e-9), hi6_r=fm["hi6"] / (fr_["hi6"] + 1e-9),
                     mos=MOS(ym) if MOS else np.nan, mosref=MOS(yr) if MOS else np.nan, faults=fl))
os.makedirs("res", exist_ok=True)
with open(f"res/critic_{TAG}.tsv", "w") as fo:
    fo.write("sid\tclass\tv6\tdur_ratio\thnr_diff_db\tflat_ratio\thi6_ratio\tmos\tmos_ref\tfaults\n")
    for r in rows: fo.write(f"{r['sid']}\t{r['cls']}\t{r['v6']:.2f}\t{r['dur_r']:.2f}\t{r['hnr_d']:.1f}\t{r['flat_r']:.2f}\t{r['hi6_r']:.2f}\t{r['mos']:.2f}\t{r['mosref']:.2f}\t{','.join(r['faults'])}\n")
cnt = collections.defaultdict(lambda: collections.Counter()); tot = collections.Counter()
for r in rows:
    tot[r["cls"]] += 1
    for f in r["faults"]: cnt[r["cls"]][f.split(" (")[0] if f.startswith("robotic") else f] += 1
print(f"CRITIC {TAG}: {len(rows)} sounds; flagged sounds {sum(1 for r in rows if r['faults'])}; no faults {sum(1 for r in rows if not r['faults'])}")
gaps = [(n / tot[c], n, tot[c], c, f) for c, d in cnt.items() for f, n in d.items()]
for fr_, n, t, c, f in sorted(gaps, reverse=True)[:8]: print(f"  {c:20s} {f:10s} {n}/{t}")
if gaps:
    fr_, n, t, c, f = max(gaps); print(f"BIGGEST GAP: {c} / {f} ({n} of {t} sounds)")
mm = [r["mos"] for r in rows if r["mos"] == r["mos"]]
if mm: print("MOS model mean %.2f vs reference %.2f (ratio %.2f)" % (np.mean(mm), np.mean([r["mosref"] for r in rows]), np.mean(mm) / np.mean([r["mosref"] for r in rows])))
ok = [(r["sid"] in EAR_OK, r["v6"]) for r in rows if r["v6"] == r["v6"]]
if ok and len({a for a, _ in ok}) == 2:
    from itertools import product
    pos = [v for a, v in ok if a]; neg = [v for a, v in ok if not a]; auc = np.mean([(p > q) + 0.5 * (p == q) for p, q in product(pos, neg)])
    print(f"calibration (only meaningful for round-9 clips): v6 vs ear labels AUC {auc:.2f}; critic 'no wrong-sound flag' agrees with ear on {np.mean([((('wrong sound' not in r['faults']) == (r['sid'] in EAR_OK))) for r in rows]):.2f}")

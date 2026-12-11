"""Post-process raw conversions and MEASURE each against its own source (no decisions here; decide.py applies thresholds). Run in .venv-a on spark.
  qf.py METHOD VOICES|all SRCLIST|all      reads raw/<method>/<voice>/<name>.wav, writes out/<method>/<voice>/<name>.wav + work/qf/<method>__<voice>.jsonl
Post-processing = round1 recipe: resample to 22050, align to the source by envelope cross-correlation, start never before 0.13 s (Seed-VC start click),
crop to the source length (stops stay short), 5 ms fade in / 20 ms fade out, peak 0.9, 16-bit.
Measures: round2/data/scripts/drift_lib (voiced fraction, COG, HF share, loud-part ratio, burst), wav2vec2-espeak DTW content distance own source vs 6 other-sound sources,
harmonics-to-noise (Praat cc, loud frames), start-click level, speaker x-vector cosine to the target reference vs to the source."""
import sys, os, json, glob, random, time, hashlib, traceback
sys.dont_write_bytecode = True
import numpy as np, soundfile as sf, librosa, torch, parselmouth
os.environ["HF_HUB_OFFLINE"] = "1"
R = os.path.expanduser("~/kamal/phonics-model"); V = R + "/round2/voices"; SR = 22050; HOP = 110
sys.path.insert(0, R + "/round2/data/scripts"); import drift_lib
method, voices, srcl = sys.argv[1:4]
vs = [x["voice"] for x in json.load(open(V + "/refs/voices.json"))] if voices == "all" else voices.split(",")
SRC = {r["name"]: r for r in map(json.loads, open(V + "/work/sources.jsonl"))}
names = list(SRC) if srcl == "all" else [l.strip() for l in open(srcl) if l.strip()]
os.makedirs(V + "/work/qf", exist_ok=True)
from transformers import Wav2Vec2ForCTC, AutoFeatureExtractor, WavLMForXVector
w2 = Wav2Vec2ForCTC.from_pretrained("facebook/wav2vec2-lv-60-espeak-cv-ft", cache_dir=R + "/hf-cache/hub").cuda().eval().half()
fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv", cache_dir=os.path.expanduser("~/.cache/huggingface/hub"))
sv = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv", cache_dir=os.path.expanduser("~/.cache/huggingface/hub")).cuda().eval()
def load22(path):
    z, sr = sf.read(path, dtype="float32"); z = z if z.ndim == 1 else z.mean(1)
    return librosa.resample(z, orig_sr=sr, target_sr=SR) if sr != SR else z
def env(y): return np.sqrt(np.convolve(y ** 2, np.ones(2 * HOP) / (2 * HOP), "same"))[::HOP]
def best_lag(src, z, pad=int(.15 * SR), span=24):
    a = env(np.concatenate([np.zeros(pad), src, np.zeros(pad)])); b = env(z); best = (-2.0, 0)
    for k in range(-span, span + 1):
        i0 = max(0, -k); m = min(len(a) - i0, len(b) - i0 - k)
        if m < 4: continue
        c = np.corrcoef(a[i0:i0 + m], b[i0 + k:i0 + k + m])[0, 1]
        if np.isfinite(c) and c > best[0]: best = (c, k)
    return best[1] * HOP, best[0]
def post(src, z):
    n = len(src); lag, cc = best_lag(src, z); st = max(int(.13 * SR), int(.15 * SR) + lag); y = z[st: st + n]
    if len(y) < n: y = np.pad(y, (0, n - len(y)))
    fi, fo = int(.005 * SR), int(.02 * SR); y = y.copy(); y[:fi] *= np.linspace(0, 1, fi); y[-fo:] *= np.linspace(1, 0, fo)
    return y / (np.abs(y).max() + 1e-9) * 0.9, lag / SR, float(cc)
def clickdb(z, sr):  # raw output: loudest level in first 100 ms re the clip peak
    e = 20 * np.log10(np.sqrt(np.convolve(z ** 2, np.ones(int(.01 * sr)) / int(.01 * sr), "same")) + 1e-9)
    return float(e[: int(.1 * sr)].max() - e.max())
def post16(y):
    y = librosa.resample(y, orig_sr=SR, target_sr=16000); e = librosa.feature.rms(y=y, frame_length=400, hop_length=160)[0]; db = 20 * np.log10(e + 1e-9)
    act = np.where(db > db.max() - 40)[0]; a, b = max(0, act[0] * 160 - 800), min(len(y), act[-1] * 160 + 400 + 800); y = y[a:b]
    return y / (np.abs(y).max() + 1e-9) * 0.9
PC = {}
def posts(key, y):
    if key not in PC:
        x = post16(y); x = np.pad(x, (0, max(0, 4000 - len(x)))); t = torch.tensor((x - x.mean()) / (x.std() + 1e-7), dtype=torch.float16).cuda()[None]
        with torch.no_grad(): PC[key] = torch.softmax(w2(t).logits[0].float(), -1).cpu().numpy()
    return PC[key]
def dtw(A, B):
    A, B = np.sqrt(A), np.sqrt(B); D, wp = librosa.sequence.dtw(X=A.T, Y=B.T, metric="cosine"); return float(D[-1, -1] / len(wp))
EC = {}
def emb(key, y, sr=SR):
    if key not in EC:
        x = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y; x = np.pad(x, (0, max(0, 8000 - len(x))))
        i = fe(x, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad(): EC[key] = torch.nn.functional.normalize(sv(input_values=i["input_values"].cuda()).embeddings[0], dim=-1).cpu().numpy()
    return EC[key]
def hnr(y):
    e = np.sqrt(np.convolve(y ** 2, np.ones(441) / 441, "same")); snd = parselmouth.Sound(y.astype("float64"), SR)
    h = snd.to_harmonicity_cc(time_step=0.01, minimum_pitch=75); t = h.xs(); v = h.values[0]
    ee = e[np.clip((t * SR).astype(int), 0, len(e) - 1)]; m = (ee > e.max() * 0.2) & (v > -100)
    return float(np.median(v[m])) if m.sum() >= 3 else None
def f0med(y):
    p = parselmouth.Sound(y.astype("float64"), SR).to_pitch_ac(time_step=.01, pitch_floor=60, pitch_ceiling=600).selected_array["frequency"]; p = p[p > 0]
    return float(np.median(p)) if len(p) else None
SY = {}
def srcinfo(nm):
    if nm not in SY:
        r = SRC[nm]; y = load22(R + "/round2/data/" + r["src_path"])
        SY[nm] = (y, drift_lib.clipfeat(R + "/round2/data/" + r["src_path"]), posts("S" + nm, y), hnr(y), emb("S" + nm, y))
    return SY[nm]
allsid = {}
for nm, r in SRC.items(): allsid.setdefault(r["sid"], []).append(nm)
TREF = {}
for v in vs:
    ry, rs = sf.read(f"{V}/refs/{v}.wav", dtype="float32"); TREF[v] = emb("T" + v, ry, rs)
    od = f"{V}/out/{method}/{v}"; os.makedirs(od, exist_ok=True); jp = f"{V}/work/qf/{method}__{v}.jsonl"
    done = {json.loads(l)["name"] for l in open(jp)} if os.path.exists(jp) else set()
    fo = open(jp, "a"); n = 0; t0 = time.time()
    for nm in names:
        rp = f"{V}/raw/{method}/{v}/{nm}.wav"
        if nm in done or not os.path.exists(rp): continue
        try:
            r = SRC[nm]; sy, S, Ps, hs, Es = srcinfo(nm); z = load22(rp); zsr = sf.info(rp).samplerate
            y, lag, cc = post(sy, z); op = f"{od}/{nm}.wav"; sf.write(op, y, SR, subtype="PCM_16")
            C = drift_lib.clipfeat(op); d, flags = drift_lib.drift(r["sid"], S, C, method)
            Pc = posts(f"{method}|{v}|{nm}", y); own = dtw(Pc, Ps)
            rnd = random.Random(int(hashlib.md5(nm.encode()).hexdigest()[:8], 16)); oth = [o for s2, L in allsid.items() if s2 != r["sid"] for o in L]
            od_ = [dtw(Pc, srcinfo(o)[2]) for o in rnd.sample(oth, 6)]; med = float(np.median(od_))
            Ec = emb(f"{method}|{v}|{nm}", y)
            rec = {"name": nm, "src": r["src"], "sid": r["sid"], "method": method, "voice": v, "lag": round(lag, 3), "env_corr": round(cc, 3), "click_db": round(clickdb(sf.read(rp, dtype="float32")[0] if zsr == SR else z, zsr if zsr == SR else SR), 1),
                   "drift": d, "flags": flags, "content_own": round(own, 4), "content_other": round(med, 4), "content_ratio": round(own / max(med, 1e-6), 3),
                   "hnr_src": hs, "hnr_conv": hnr(y), "f0_conv": f0med(y), "cos_tgt": round(float(Ec @ TREF[v]), 3), "cos_src": round(float(Ec @ Es), 3), "dur": round(len(y) / SR, 3)}
            fo.write(json.dumps(rec) + "\n"); fo.flush(); n += 1
        except Exception: print("FAIL", method, v, nm, traceback.format_exc()[-400:], flush=True)
    print("DONE", method, v, n, round(time.time() - t0), flush=True)

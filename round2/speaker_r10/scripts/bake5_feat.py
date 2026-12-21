import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bake5_lib import *
import librosa
def feats2(y, sr):
    y = librosa.resample(y, orig_sr=sr, target_sr=16000) if sr != 16000 else y; y = y / (np.abs(y).max() + 1e-9)
    a = np.where(np.abs(y) > 0.02)[0]
    if len(a) < 800: return {}
    y = y[a[0]:a[-1] + 1]
    f0 = librosa.yin(y, fmin=70, fmax=400, sr=16000, frame_length=800, hop_length=160)
    rms = librosa.feature.rms(y=y, frame_length=800, hop_length=160)[0][:len(f0)]; v = rms > 0.2 * rms.max(); f = f0[:len(rms)][v[:len(f0)]] if v.any() else f0
    # normalised autocorr peak (periodicity) per voiced frame
    hn = []
    for i in range(0, len(y) - 800, 160):
        x = y[i:i + 800]; x = x - x.mean()
        if np.abs(x).max() < 0.2 * 1: continue
        ac = np.correlate(x, x, "full")[799:]; ac = ac / (ac[0] + 1e-9); hn.append(ac[40:230].max())
    cen = librosa.feature.spectral_centroid(y=y, sr=16000)[0]; zc = librosa.feature.zero_crossing_rate(y, frame_length=400, hop_length=160)[0]
    return {"f0cv": float(np.std(np.log(f)) if len(f) > 3 else 0), "per": float(np.mean(hn)) if hn else None, "censtd": float(cen.std() / (cen.mean() + 1e-9)), "rmscv": float(rms.std() / (rms.mean() + 1e-9)), "zc": float(zc.mean())}
if __name__ == "__main__":
    d = json.load(open(f"{B5}/mosval.json")); man = json.load(open(f"{B3}/bar/manifest.json")); H = []; Lv = []
    for s in man["sounds"]:
        sid = s["sid"]
        for r in d["human"].get(sid, []): y, sr = load(f"{B3}/bar/{r["f"]}"); H.append({**r, **feats2(y, sr)})
        if sid in d["live"]: y, sr = load(f"{LIVE}/best_clean/{sid}.wav"); Lv.append({**d["live"][sid], **feats2(y, sr)})
    def auc(a, b): return np.mean([[x > y for y in b] for x in a])
    for k in ("mos", "flux", "f0cv", "per", "censtd", "rmscv", "zc", "sf"):
        h = [r[k] for r in H if r.get(k) is not None]; l = [r[k] for r in Lv if r.get(k) is not None]; print(k, "human med", round(np.median(h), 3), "live med", round(np.median(l), 3), "AUC h>l", round(auc(h, l), 3))

"""Stage 3 (.venv-a): crop converted sentences to source length (aligned by envelope), peak 0.9, write sent/wavs + sent_conv.jsonl."""
import json, os, numpy as np, soundfile as sf, librosa
R = os.path.expanduser("~/kamal/phonics-model"); S = f"{R}/round2/speaker_piper/sent"; SR = 22050; HOP = 110
os.makedirs(f"{S}/wavs", exist_ok=True)
def env(y): return np.sqrt(np.convolve(y**2, np.ones(2*HOP)/(2*HOP), "same"))[::HOP]
def best_lag(src, z, pad=int(0.15*SR), span=24):
    a = env(np.concatenate([np.zeros(pad), src, np.zeros(pad)])); b = env(z); best = (-2.0, 0)
    for k in range(-span, span + 1):
        i0 = max(0, -k); m = min(len(a) - i0, len(b) - i0 - k)
        if m < 4: continue
        c = np.corrcoef(a[i0:i0 + m], b[i0 + k:i0 + k + m])[0, 1]
        if np.isfinite(c) and c > best[0]: best = (c, k)
    return best[1] * HOP, best[0]
out = []
for l in open(f"{S}/sent_src.jsonl"):
    r = json.loads(l); f = f"{S}/vc_raw/{r['id']}.wav"
    if not os.path.exists(f): continue
    src, _ = librosa.load(r["path"], sr=SR, mono=True); z, sr = sf.read(f, dtype="float32"); z = z if z.ndim == 1 else z.mean(1)
    if sr != SR: z = librosa.resample(z, orig_sr=sr, target_sr=SR)
    lag, cc = best_lag(src, z); st = max(int(0.13 * SR), int(0.15 * SR) + lag); y = z[st: st + len(src)]
    if cc < 0.5 or len(y) < len(src) * 0.9: print("skip", r["id"], round(cc, 2)); continue
    y = y.copy(); fi, fo = int(.005 * SR), int(.02 * SR); y[:fi] *= np.linspace(0, 1, fi); y[-fo:] *= np.linspace(1, 0, fo); y = y / (np.abs(y).max() + 1e-9) * 0.9
    sf.write(f"{S}/wavs/{r['id']}.wav", y, SR, subtype="PCM_16"); r["wav"] = f"{S}/wavs/{r['id']}.wav"; r["cc"] = float(cc); out.append(r)
with open(f"{S}/sent_conv.jsonl", "w") as f:
    for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
print("kept", len(out))

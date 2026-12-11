"""Post-process Seed-VC output and build Piper CSVs. Run in .venv-a on spark.
1. crop each converted clip to the source length (cut the added tail), aligned by onset;
   fade, peak-normalise to 0.9, 22050 Hz mono 16-bit  -> data/wavs_A/
2. unconverted PolyU clips (the single best one-voice source) -> data/wavs_B/
3. CSVs: file|text|ids (phoneme-id mode, ^ _ ph _ $), phonemes.json as e0-mech."""
import json, os, numpy as np, soundfile as sf, librosa, collections
R = os.path.expanduser("~/kamal/phonics-model"); D = f"{R}/round1/data"; SR = 22050
ids = json.load(open(f"{R}/round1/scripts/ids.json"))
cfg = json.load(open(f"{R}/ckpt/en/en_GB/alba/medium/config.json"))
json.dump({k: v[0] for k, v in cfg["phoneme_id_map"].items()}, open(f"{D}/phonemes.json", "w"), ensure_ascii=False, indent=1)
for d in ("wavs_A", "wavs_B"): os.makedirs(f"{D}/{d}", exist_ok=True)
VOICED = {"cons-v", "cons-z", "digraph-zh", "digraph-th-voiced"}   # converted with Seed-VC f0 44k
COGS = {"cons-s", "cons-f", "digraph-sh", "digraph-th-quiet", "cons-h", "cons-v", "cons-z", "digraph-zh", "digraph-th-voiced"}
import parselmouth
def measure(y):
    """voiced-frame fraction (Praat pitch, loud frames), spectral centre of gravity (loud part), loud-part length (within 20 dB of peak)."""
    e = np.sqrt(np.convolve(y**2, np.ones(441)/441, "same")); loud = e > e.max() * 0.1
    sec = np.where(loud)[0]; seg = y[sec[0]:sec[-1] + 1] if len(sec) else y
    p = parselmouth.Sound(y.astype("float64"), SR).to_pitch(time_step=0.01, pitch_floor=75, pitch_ceiling=500).selected_array["frequency"]
    t = np.arange(len(p)) * 0.01 + 0.0; idx = np.clip((t * SR).astype(int), 0, len(e) - 1); m = loud[idx]
    vf = float((p[m] > 0).mean()) if m.any() else 0.0
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), 4096)) ** 2; fr = np.fft.rfftfreq(4096, 1 / SR)
    return {"vf": vf, "cog": float((fr * S).sum() / (S.sum() + 1e-12)), "loud": float(loud.sum() / SR)}
HOP = 110  # 5 ms
def env(y):
    return np.sqrt(np.convolve(y**2, np.ones(2*HOP)/(2*HOP), "same"))[::HOP]
def best_lag(src, z, pad=int(0.15*SR), span=24):
    """lag (samples) of the converted clip vs the padded source, by envelope cross-correlation (+-120 ms).
    Positive lag: the sound starts later in the converted clip."""
    sp = np.concatenate([np.zeros(pad), src, np.zeros(pad)]); a = env(sp); b = env(z)
    best = (-2.0, 0)
    for k in range(-span, span + 1):
        i0 = max(0, -k); m = min(len(a) - i0, len(b) - i0 - k)   # a[i] vs b[i+k]
        if m < 4: continue
        c = np.corrcoef(a[i0:i0 + m], b[i0 + k:i0 + k + m])[0, 1]
        if np.isfinite(c) and c > best[0]: best = (c, k)
    return best[1] * HOP, best[0]
rows = [json.loads(l) for l in open(f"{D}/train_src.jsonl")]
A, B, rep, cand = [], [], [], []
for x in rows:
    src, _ = librosa.load(x["path"], sr=SR, mono=True); n = len(src)
    # B: unconverted PolyU originals (British, 45 sounds, one voice)
    if "PolyU" in x["source"]:
        y = src / (np.abs(src).max() + 1e-9) * 0.9
        sf.write(f"{D}/wavs_B/{x['id']}.wav", y, SR, subtype="PCM_16"); B.append(x)
    voiced = x["sid"] in VOICED
    f = f"{D}/{'vc_raw_f0' if voiced else 'vc_raw'}/{x['id']}.wav"
    if not os.path.exists(f): continue
    z, sr = sf.read(f, dtype="float32"); z = z if z.ndim == 1 else z.mean(1)
    if sr != SR: z = librosa.resample(z, orig_sr=sr, target_sr=SR)
    lag, cc = best_lag(src, z)
    st = max(int(0.13*SR), int(0.15*SR) + lag); y = z[st:st + n]   # never earlier than 0.13 s: skips Seed-VC's start click
    if len(y) < n: y = np.pad(y, (0, n - len(y)))                   # also cuts the added tail: length = source length
    fi, fo = int(.005*SR), int(.02*SR); y = y.copy(); y[:fi] *= np.linspace(0, 1, fi); y[-fo:] *= np.linspace(1, 0, fo)
    y = y / (np.abs(y).max() + 1e-9) * 0.9
    ms, mc = measure(src), measure(y)
    why = []
    if cc < 0.6: why.append(f"envelope corr {cc:.2f}")
    if abs(mc["vf"] - ms["vf"]) > 0.4: why.append(f"voiced frac {ms['vf']:.2f}->{mc['vf']:.2f}")
    if x["sid"] in COGS and not (0.5 <= mc["cog"] / max(ms["cog"], 1) <= 2.0): why.append(f"COG {ms['cog']:.0f}->{mc['cog']:.0f}")
    if not (0.7 <= mc["loud"] / max(ms["loud"], 1e-3) <= 1.4): why.append(f"loud part {ms['loud']:.2f}->{mc['loud']:.2f} s")
    rec = dict(id=x["id"], sid=x["sid"], variant="f0_44k" if voiced else "plain", src_s=round(n/SR, 3), lag_s=round(lag/SR, 3), env_corr=round(float(cc), 3),
               vf_src=round(ms["vf"], 2), vf_conv=round(mc["vf"], 2), cog_src=round(ms["cog"]), cog_conv=round(mc["cog"]), loud_src=round(ms["loud"], 3), loud_conv=round(mc["loud"], 3), drop=why)
    rep.append(rec); cand.append((x, y, rec))
# drop drifted clips, but keep the best-correlated clip of a sound if every clip of it would be dropped
keep = []
for sid in {r[0]["sid"] for r in cand}:
    c = [t for t in cand if t[0]["sid"] == sid]; good = [t for t in c if not t[2]["drop"]]
    if not good: good = [max(c, key=lambda t: t[2]["env_corr"])]; good[0][2]["drop"].append("(kept: only clip of the sound)")
    keep += good
for x, y, rec in keep:
    sf.write(f"{D}/wavs_A/{x['id']}.wav", y, SR, subtype="PCM_16"); A.append(x)
def csv(name, rr, d):
    with open(f"{D}/{name}", "w") as f:
        for x in rr: f.write(f"{x['id']}.wav|{x['sid']}|{' '.join(map(str, ids[x['sid']]))}\n")
csv("metadata_A.csv", A, "wavs_A"); csv("metadata_B.csv", B, "wavs_B")
json.dump(rep, open(f"{D}/vc_post_report.json", "w"))
print("A", len(A), "clips", round(sum(x["dur"] for x in A)/60, 2), "min;", "B", len(B), "; dropped", len(rep) - len(A))
for r in rep:
    if r["drop"]: print("  drop", r["id"][-34:], r["drop"])
print("A sounds", len({x['sid'] for x in A}), "B sounds", len({x['sid'] for x in B}))
if rep: print("mean lag", np.mean([r["lag_s"] for r in rep]), "env corr mean", np.mean([r["env_corr"] for r in rep]), "min", min(r["env_corr"] for r in rep))

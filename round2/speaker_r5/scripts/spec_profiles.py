"""Per-sound long-term spectrum profile (mean log-mel over active frames, level removed) of the real clips (all 315 ear-approved real clips of that sound) and the gap to a model row.
 python -I spec_profiles.py build              -> res/real_profile.json  {sid: [80 floats]}  (level-free shape)
 python -I spec_profiles.py delta clips_row.jsonl out.json  -> {sid: [80]} = real - model (clipped +-1.6 ln = 14 dB, mean removed); the model-domain correction.
Used (a) as a diagnostic (where the model differs from the real clips) and (b) as a per-sound mel correction table baked into the tiny model."""
import os, sys, json, numpy as np, soundfile as sf, librosa, collections
R = os.path.expanduser("~/kamal/phonics-model"); H = f"{R}/round2/speaker_r5"
FB = librosa.filters.mel(sr=22050, n_fft=1024, n_mels=80, fmin=0, fmax=11025)
def prof(p):
    y, sr = sf.read(p, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    if sr != 22050: y = librosa.resample(y, orig_sr=sr, target_sr=22050)
    S = np.abs(librosa.stft(y, n_fft=1024, hop_length=256)); lm = np.log(np.maximum(FB @ S, 1e-5)); e = lm.max(0); act = e > e.max() - 3.5
    if act.sum() < 2: return None
    m = lm[:, act].mean(1); return m - m.mean()
if sys.argv[1] == "build":
    g = collections.defaultdict(list)
    for l in open(f"{H}/res/eval_real.jsonl"):
        r = json.loads(l); q = prof(r["path"])
        if q is not None: g[r["sid"]].append(q)
    json.dump({k: np.mean(v, 0).tolist() for k, v in g.items()}, open(f"{H}/res/real_profile.json", "w")); print(len(g))
else:
    real = json.load(open(f"{H}/res/real_profile.json")); out = {}; big = []
    for l in open(sys.argv[2]):
        r = json.loads(l); q = prof(r["path"])
        if q is None or r["sid"] not in real: continue
        d = np.clip(np.array(real[r["sid"]]) - q, -1.6, 1.6); d -= d.mean(); out[r["sid"]] = d.tolist(); big.append((r["sid"], float(np.abs(np.array(real[r["sid"]]) - q).mean())))
    json.dump(out, open(sys.argv[3], "w")); print("mean abs gap (ln) per sound, worst 12:", sorted(big, key=lambda x: -x[1])[:12], "mean", np.mean([b for _, b in big]))

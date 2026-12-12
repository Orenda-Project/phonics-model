"""Per-sound length table for round 5 = median ACTIVE length (above -35 dB) + 0.07 s of fades of the real ear-approved clips of that sound (all 315: human, ReadingCraft, website), clipped to 0.15-1.2 s.
Replaces round 4's 'median of the training clips' (which included converted clips, longer: schwa 0.54 s while real clips are 0.2-0.3 s). Also prints round 4 for comparison."""
import os, json, numpy as np, soundfile as sf, collections, librosa
R = os.path.expanduser("~/kamal/phonics-model"); H = f"{R}/round2/speaker_r5"
g = collections.defaultdict(list)
for l in open(f"{H}/res/eval_real.jsonl"):
    r = json.loads(l); y, sr = sf.read(r["path"], dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    e = librosa.feature.rms(y=y, frame_length=int(sr * 0.02), hop_length=int(sr * 0.005))[0]; g[r["sid"]].append((e > e.max() * 10 ** (-35 / 20)).sum() * 0.005 + 0.07)
old = json.load(open(f"{R}/round2/speaker_r4/natural_lengths.json")); new = {k: float(np.clip(np.median(v), 0.15, 1.2)) for k, v in g.items()}
json.dump(new, open(f"{H}/res/lengths_r5.json", "w"), indent=1)
for k in sorted(new, key=lambda k: -abs(new[k] - old[k]))[:14]: print(f"{k:18s} r4 {old[k]:.2f}  r5 {new[k]:.2f}  n={len(g[k])}")

# final table: stops/ch keep round 4 natural lengths (burst shape tuned on them); everything else = real-clip active length; ear: schwa and short-oo too long -> caps
STOPS = {"stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"}
fin = {k: (old[k] if k in STOPS else new[k]) for k in old}; fin["schwa"] = min(fin["schwa"], 0.35); fin["short-oo"] = min(fin["short-oo"], 0.40)
json.dump(fin, open(f"{H}/res/lengths_r5_final.json", "w"), indent=1); print("schwa", fin["schwa"], "short-oo", fin["short-oo"])

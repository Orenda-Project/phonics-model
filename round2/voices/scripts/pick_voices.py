"""Pick the final target voices from refs/cand_stats.json; write refs/vNN.wav (24 kHz mono, peak 0.9, <= 14 s) and refs/voices.json. .venv-a"""
import os, json, numpy as np, soundfile as sf, librosa
V = os.path.expanduser("~/kamal/phonics-model/round2/voices"); st = json.load(open(V + "/refs/cand_stats.json"))
# (candidate, label, accent, gender, group)
C = [("o_alice", "British woman, bright (owner's reference voice)", "British", "woman", "adult"),
     ("k_bf_emma", "British woman, mid", "British", "woman", "adult"),
     ("p_en_GB-jenny_dioco-medium", "British woman, clear and light", "British", "woman", "adult"),
     ("k_af_heart", "American woman, mid", "American", "woman", "adult"),
     ("k_af_aoede", "American woman, clear", "American", "woman", "adult"),
     ("k_af_kore", "American woman, low", "American", "woman", "adult"),
     ("p_en_US-kristin-medium", "American woman, low and warm", "American", "woman", "adult"),
     ("k_bm_george", "British man, mid", "British", "man", "adult"),
     ("p_en_GB-northern_english_male-medium", "British man, northern accent, low", "British", "man", "adult"),
     ("k_bm_fable", "British man, low, older-sounding (by pitch only, not checked by ear)", "British", "man", "older"),
     ("k_am_michael", "American man, low, mature", "American", "man", "older"),
     ("p_en_US-ryan-high", "American man, mid", "American", "man", "adult"),
     ("k_am_eric", "American man, mid-high", "American", "man", "adult"),
     ("c_jessica_hi", "child-friendly higher woman, gentle (pitch-raised synthetic)", "American", "woman", "child_friendly"),
     ("c_lily_hi", "child-friendly very high voice, small and bright (pitch-raised synthetic)", "British", "woman", "child_friendly")]
E = {n: np.array(st[n]["emb"]) for n, *_ in C}
names = [c[0] for c in C]; M = np.array([[1 - E[a] @ E[b] for b in names] for a in names])
print("min pairwise embedding distance per voice (nearest other kept voice), f0:")
for i, c in enumerate(C):
    j = int(np.argsort(M[i])[1]); print(f"v{i+1:02d} {c[0]:38s} f0 {st[c[0]]['f0']:4.0f} hnr {st[c[0]]['hnr']:4.1f} nearest v{j+1:02d} {M[i][j]:.3f}")
out = []
for i, (n, lab, acc, g, grp) in enumerate(C):
    y, sr = librosa.load(f"{V}/refs/cand/{n}.wav", sr=24000, mono=True)
    if len(y) > 14.5 * 24000: y = y[: int(14.5 * 24000)]
    y = y / np.abs(y).max() * 0.9
    sf.write(f"{V}/refs/v{i+1:02d}.wav", y, 24000)
    out.append({"voice": f"v{i+1:02d}", "label": lab, "accent": acc, "gender": g, "group": grp, "cand": n, "f0": round(st[n]["f0"]), "hnr": round(st[n]["hnr"], 1),
                "dur": round(len(y) / 24000, 1), "nearest": f"v{int(np.argsort(M[i])[1])+1:02d}", "nearest_dist": round(float(np.sort(M[i])[1]), 3)})
json.dump(out, open(V + "/refs/voices.json", "w"), indent=1)
print("global min dist", np.sort(M[np.triu_indices(len(C), 1)])[:5])

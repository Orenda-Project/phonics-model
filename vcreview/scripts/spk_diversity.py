"""Speaker diversity of a trial: x-vector (microsoft/wavlm-base-plus-sv) centroids + median F0, for the converted clips per target voice,
the real utterances of each target speaker, the owner's 'Alice' conversions, and the two source speakers.
  python scripts/spk_diversity.py MODE   (MODE = f0|plain|cbvc; reads trial/manifest_MODE.jsonl)   Run in vcreview/ with ../.venv-a
Caveat: x-vectors of 0.3-0.9 s isolated sounds are weak; real target utterances are full sentences, so absolute similarity to them is low for every model.
Use the comparison between voices, not the absolute numbers."""
import sys, os, json, glob
import numpy as np, librosa, torch
V = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
H = os.path.abspath(os.path.join(V, ".."))
mode = sys.argv[1]
from transformers import AutoFeatureExtractor, WavLMForXVector
fe = AutoFeatureExtractor.from_pretrained("microsoft/wavlm-base-plus-sv")
m = WavLMForXVector.from_pretrained("microsoft/wavlm-base-plus-sv").cuda().eval()


def emb(path):
    y, _ = librosa.load(path, sr=16000, mono=True)
    y = np.pad(y, (0, max(0, 8000 - len(y))))
    x = fe(y, sampling_rate=16000, return_tensors="pt", padding=True)
    with torch.no_grad():
        e = m(input_values=x["input_values"].cuda()).embeddings[0]
    return torch.nn.functional.normalize(e, dim=-1).cpu().numpy()


def f0med(path):
    y, _ = librosa.load(path, sr=16000, mono=True)
    f, v, _ = librosa.pyin(y, fmin=60, fmax=500, sr=16000)
    f = f[v] if v is not None and v.any() else np.array([])
    return float(np.median(f)) if len(f) else None


def cent(E):
    c = np.mean(E, 0)
    return c / np.linalg.norm(c)


rows = [json.loads(l) for l in open(os.path.join(V, "trial", f"manifest_{mode}.jsonl"))]
voices = sorted({r["spk"] for r in rows})
out = {"mode": mode}
real = {}
for v in voices:
    spk = v[3:]
    real[v] = np.stack([emb(f) for f in sorted(glob.glob(os.path.join(V, "voices", spk, "real_*.wav")))])
conv, f0 = {}, {}
for v in voices:
    X = [r for r in rows if r["spk"] == v]
    conv[v] = np.stack([emb(os.path.join(V, r["path"])) for r in X])
    VOIC = ("short-a", "short-e", "short-i", "short-o", "short-u", "short-oo", "schwa", "long-a", "long-e", "long-i", "long-o", "cons-m", "cons-n", "cons-l", "cons-v", "cons-z")
    vals = [f0med(os.path.join(V, r["path"])) for r in X if r["sid"] in VOIC]
    f0[v] = float(np.median([x for x in vals if x]))
# Alice (owner's conversions, same model) and the sources
tagmap = {"f0": "seedf0", "plain": "seed", "cbvc": "cbvc"}
alice = sorted(glob.glob(os.path.expanduser("~/kamal/vc-phon/out/*__" + tagmap[mode] + ".wav")))
Ealice = np.stack([emb(f) for f in alice])
Aref = emb(os.path.expanduser("~/kamal/vc-phon/alice_ref.wav"))
src = {"teacher": [r for r in map(json.loads, open(os.path.join(H, "refdata", "manifest.jsonl"))) if r["source"] == "human_ak2"],
       "course": [r for r in map(json.loads, open(os.path.join(H, "refdata", "manifest.jsonl"))) if r["source"] == "readingcraft"]}
Esrc = {k: np.stack([emb(os.path.join(H, "refdata", r["path"])) for r in v]) for k, v in src.items()}
f0["alice"] = float(np.median([x for x in (f0med(f) for f in alice[:60]) if x]))
cents = {**{f"out_{v}": cent(conv[v]) for v in voices}, "out_alice": cent(Ealice)}
rcents = {f"real_{v}": cent(real[v]) for v in voices}
rcents["alice_ref"] = Aref
for k in Esrc: rcents[f"src_{k}"] = cent(Esrc[k])


def cd(a, b): return float(1 - a @ b)
names = list(cents)
out["output_centroid_cosdist"] = {a: {b: round(cd(cents[a], cents[b]), 3) for b in names} for a in names}
iu = [(a, b) for i, a in enumerate(names[:-1]) for b in names[:-1][i + 1:]]
out["mean_pairwise_dist_6_outputs"] = round(float(np.mean([cd(cents[a], cents[b]) for a, b in iu])), 3)
rn = [k for k in rcents if k.startswith("real_")]
out["mean_pairwise_dist_6_real_targets_(full sentences)"] = round(float(np.mean([cd(rcents[a], rcents[b]) for i, a in enumerate(rn) for b in rn[i + 1:]])), 3)
out["mean_dist_output_to_alice"] = round(float(np.mean([cd(cents[f"out_{v}"], cents["out_alice"]) for v in voices])), 3)
out["dist_output_to_its_own_target_real"] = {v: round(cd(cents[f"out_{v}"], rcents[f"real_{v}"]), 3) for v in voices}
out["dist_output_to_source_teacher_course"] = {v: [round(cd(cents[f"out_{v}"], rcents["src_teacher"]), 3), round(cd(cents[f"out_{v}"], rcents["src_course"]), 3)] for v in voices}
out["dist_alice_out_to_alice_ref"] = round(cd(cents["out_alice"], Aref), 3)
# does an output clip look more like its own target than like the other five targets (nearest real centroid among the 6 targets)?
ok = tot = 0
for v in voices:
    for e in conv[v]:
        d = {u: cd(e, rcents[f"real_{u}"]) for u in voices}
        ok += min(d, key=d.get) == v; tot += 1
out["clip_nearest_real_target_is_own"] = f"{ok} of {tot}"
# leave-one-out among outputs: can a clip be assigned to its voice by the other clips of that voice? (are the 6 voices separable at all)
ok = tot = 0
for v in voices:
    for i, e in enumerate(conv[v]):
        d = {}
        for u in voices:
            Eu = conv[u] if u != v else np.delete(conv[u], i, 0)
            d[u] = cd(e, cent(Eu))
        ok += min(d, key=d.get) == v; tot += 1
out["clip_assigned_to_own_voice_leave_one_out"] = f"{ok} of {tot}"
out["median_f0_Hz_outputs"] = {k: round(x) for k, x in f0.items()}
out["median_f0_Hz_target_ref"] = json.load(open(os.path.join(V, "voices", "voices.json")))
out["median_f0_Hz_target_ref"] = {k: v["median_f0"] for k, v in out["median_f0_Hz_target_ref"].items()}
json.dump(out, open(os.path.join(V, "results", f"speaker_{mode}.json"), "w"), indent=1)
print(json.dumps(out, indent=1))

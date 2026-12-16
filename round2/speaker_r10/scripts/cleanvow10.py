"""Cut the added vowel off isolated consonant TRAINING clips (root cause of m="ma", n="na", sh="sha": the iso + aug clips carry it; phonrec10 hears "m aː", "ʃ ɑ").
For each iso_/aug_ row of a holdable/glide consonant: greedy CTC frames (wav2vec2-lv-60-espeak); if a vowel follows the consonant, cut 10 ms before the vowel's first frame,
30 ms fade, re-check; keep the cut clip only if the re-check hears the consonant and no vowel. Clean clips pass unchanged.
usage: cleanvow10.py META_CSV OUTDIR  -> OUTDIR/wavs/cv_*.wav, OUTDIR/map.tsv (orig -> new|drop|keep, phones before/after)"""
import os, sys, json
KM = os.path.expanduser("~/kamal/phonics-model"); os.environ["HF_HOME"] = KM + "/hf-cache"; os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, torch, soundfile as sf, librosa, huggingface_hub
from transformers import AutoModelForCTC
META, OUT = sys.argv[1], sys.argv[2]; os.makedirs(f"{OUT}/wavs", exist_ok=True)
S = f"{KM}/round2/speaker_r10"; W = f"{S}/data/mix/wavs"
M = "facebook/wav2vec2-lv-60-espeak-cv-ft"; vocab = json.load(open(huggingface_hub.hf_hub_download(M, "vocab.json"))); inv = {v: k for k, v in vocab.items()}
model = AutoModelForCTC.from_pretrained(M).eval(); torch.set_num_threads(6)
EXP = {"cons-m": "m", "cons-n": "n", "digraph-ng": "ŋ n", "cons-l": "l", "cons-r": "ɹ r", "cons-f": "f", "cons-s": "s", "digraph-sh": "ʃ", "digraph-th-quiet": "θ",
       "cons-v": "v", "cons-z": "z", "digraph-zh": "ʒ", "digraph-th-voiced": "ð", "cons-y": "j", "cons-w": "w", "cons-h": "h"}
V = set("aeiouɑɐəɛɪʊʌɔæɒʉøɜɯɤœɨ"); isv = lambda t: any(c in V for c in t)
ids = {}
for l in open(f"{KM}/round2/vctk_cuts/metadata_cuts_approved.csv"):
    f, s, p = l.strip().split("|"); ids[p.split(" 250 ", 1)[1]] = f.split("_", 1)[1].rsplit("_", 1)[0]
PAD = 3200
def frames(y16):
    x = np.concatenate([np.zeros(PAD, "float32"), y16, np.zeros(PAD, "float32")]); x = (x - x.mean()) / (x.std() + 1e-7)
    with torch.no_grad(): a = model(torch.from_numpy(x)[None]).logits[0].argmax(-1).tolist()
    seg, prev = [], None  # (token, first frame)
    for i, t in enumerate(a):
        if t != prev and inv[t] not in ("<pad>", "<s>", "</s>", "<unk>"): seg.append((inv[t], i))
        prev = t
    return seg, len(x) / len(a)  # samples (16 kHz, padded) per frame
log = open(f"{OUT}/map.tsv", "w"); n = {"keep": 0, "cut": 0, "drop": 0, "skip": 0}
for l in open(META):
    f, spk, p = l.strip().split("|")
    if not f.startswith(("iso_", "aug_")) or " 250 " not in p: continue
    sid = ids.get(p.split(" 250 ", 1)[1])
    if sid not in EXP: n["skip"] += 1; continue
    y, sr = sf.read(f"{W}/{f}", dtype="float32"); y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
    seg, spf = frames(y16); ph = " ".join(t for t, _ in seg); ex = EXP[sid].split()
    ci = next((k for k, (t, _) in enumerate(seg) if t in ex), None)
    if not any(isv(t) for t, _ in seg) and ci is not None: n["keep"] += 1; log.write(f"{f}\t{sid}\tkeep\t{ph}\t\n"); continue
    vi = next((k for k in range(ci + 1, len(seg)) if isv(seg[k][0])), None) if ci is not None else None
    if vi is None or any(isv(t) for t, _ in seg[:ci]): n["drop"] += 1; log.write(f"{f}\t{sid}\tdrop\t{ph}\t\n"); continue
    cut16 = int(seg[vi][1] * spf) - PAD - 160; c = int(cut16 * sr / 16000)
    if c < int(0.08 * sr): n["drop"] += 1; log.write(f"{f}\t{sid}\tdrop_short\t{ph}\t\n"); continue
    z = y[:c].copy(); fo = int(0.03 * sr); z[-fo:] *= np.linspace(1, 0, fo)
    seg2, _ = frames(librosa.resample(z, orig_sr=sr, target_sr=16000)); ph2 = " ".join(t for t, _ in seg2)
    if any(isv(t) for t, _ in seg2) or not any(t in ex for t, _ in seg2): n["drop"] += 1; log.write(f"{f}\t{sid}\tdrop_recheck\t{ph}\t{ph2}\n"); continue
    sf.write(f"{OUT}/wavs/cv_{f}", z, sr); n["cut"] += 1; log.write(f"{f}\t{sid}\tcut\t{ph}\t{ph2}\n")
print(n)

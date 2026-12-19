"""Strict-clean scan (speaker families Ys / Yw / Yf, 2026-12-19). CPU, phone recogniser facebook/wav2vec2-lv-60-espeak-cv-ft (the same critic as phonrec10.py / cleanvow_all10.py).
Fills the gaps that cleanvow_all10 left: (1) flag-250 STOP / ch rows of metadata_Y6 (cleanvow_all10 skipped stops: 'a short release is their sound'), phones recorded so the strict builder can drop the ones with a vowel after the stop;
(2) flag-249 VCTK cut rows ('cut_') of the weak sounds that cleanvow_all10 called 'cutdirty' (vowel heard): cut 10 ms before the vowel onset, 30 ms fade, re-check; kept as cq_<file>.wav only if the re-check hears no vowel and the target.
usage: strict_scan10.py  -> data/mix/strictY/{stops.tsv, cuts.tsv, wavs/cq_*.wav}   (resumable: skips files already in the tsv; THREADS env, default 3)"""
import os, sys, json, glob
KM = os.path.expanduser("~/kamal/phonics-model"); os.environ["HF_HOME"] = KM + "/hf-cache"; os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, torch, soundfile as sf, librosa, huggingface_hub
from transformers import AutoModelForCTC
S = f"{KM}/round2/speaker_r10"; D = f"{S}/data/mix"; W = f"{D}/wavs"; OUT = f"{D}/strictY"; os.makedirs(f"{OUT}/wavs", exist_ok=True)
M = "facebook/wav2vec2-lv-60-espeak-cv-ft"; vocab = json.load(open(huggingface_hub.hf_hub_download(M, "vocab.json"))); inv = {v: k for k, v in vocab.items()}
model = AutoModelForCTC.from_pretrained(M).eval(); torch.set_num_threads(int(os.environ.get("THREADS", "3")))
EXP = {"stop-p": "p", "stop-b": "b", "stop-t": "t ʈ", "stop-d": "d ɖ", "stop-ck": "k", "stop-g": "ɡ g", "stop-j": "dʒ d ʒ", "digraph-ch": "tʃ t ʃ",
       "cons-l": "l", "cons-y": "j", "cons-w": "w", "cons-r": "ɹ r", "digraph-ng": "ŋ n", "extra-qu": "k kw w", "digraph-zh": "ʒ", "digraph-th-quiet": "θ"}
V = set("aeiouɑɐəɛɪʊʌɔæɒʉøɜɯɤœɨ"); isv = lambda t: any(c in V for c in t)
ids = json.load(open(f"{KM}/round2/speaker_piper/scripts/ids2.json")); key = {" ".join(map(str, b[2:])): s for s, b in ids.items()}
def sid_of(p):
    for fl in ("250", "249"):
        if f" {fl} " in p:
            r = p.split(f" {fl} ", 1)[1]; return key.get(r[2:] if r.startswith("0 ") else r), fl
    return None, None
PAD = 3200
def frames(y16):
    x = np.concatenate([np.zeros(PAD, "float32"), y16, np.zeros(PAD, "float32")]); x = (x - x.mean()) / (x.std() + 1e-7)
    with torch.no_grad(): a = model(torch.from_numpy(x)[None]).logits[0].argmax(-1).tolist()
    seg, prev = [], None
    for i, t in enumerate(a):
        if t != prev and inv[t] not in ("<pad>", "<s>", "</s>", "<unk>"): seg.append((inv[t], i))
        prev = t
    return seg, len(x) / len(a)
def rd(f):
    y, sr = sf.read(f"{W}/{f}", dtype="float32"); y = y.mean(1) if y.ndim > 1 else y; return y, sr
def done(p): return {l.split("\t")[0] for l in open(p)} if os.path.exists(p) else set()
LIM = int(os.environ.get("LIMIT", "0")); WEAK = {"cons-l", "cons-y", "cons-w", "cons-r", "digraph-ng", "extra-qu", "digraph-zh", "digraph-th-quiet"}
cut_map = {}
for f in glob.glob(f"{D}/cleanvowY/map*.tsv"):
    for l in open(f): t = l.rstrip("\n").split("\t"); cut_map[t[0]] = t[2]
st_done, cu_done = done(f"{OUT}/stops.tsv"), done(f"{OUT}/cuts.tsv"); st_log, cu_log = open(f"{OUT}/stops.tsv", "a"), open(f"{OUT}/cuts.tsv", "a"); n = [0, 0]
LINES = open(f"{D}/metadata_Y6.csv").readlines()
if os.environ.get("REV"): LINES = LINES[::-1]   # a second worker can start from the end (both append to the same tsv files; the builder reads them as dicts)
for l in LINES:
    f, spk, p = l.rstrip("\n").split("|"); sid, fl = sid_of(p)
    if sid is None: continue
    if fl == "250" and sid.startswith("stop") or sid == "digraph-ch" and fl == "250":
        if f in st_done or (LIM and n[0] >= LIM): continue
        y, sr = rd(f); seg, _ = frames(librosa.resample(y, orig_sr=sr, target_sr=16000)); ph = " ".join(t for t, _ in seg)
        hit = any(t in EXP[sid].split() for t, _ in seg); st_log.write(f"{f}\t{sid}\t{'vowel' if any(isv(t) for t, _ in seg) else 'novowel'}\t{'target' if hit else 'notarget'}\t{ph}\n"); st_log.flush(); n[0] += 1
    elif fl == "249" and sid in WEAK and f.startswith("cut_") and cut_map.get(f) == "cutdirty":
        if f in cu_done or (LIM and n[1] >= LIM): continue
        y, sr = rd(f); seg, spf = frames(librosa.resample(y, orig_sr=sr, target_sr=16000)); ph = " ".join(t for t, _ in seg); ex = EXP[sid].split()
        ci = next((k for k, (t, _) in enumerate(seg) if t in ex), None); res = "drop"; ph2 = ""
        vi = next((k for k in range(ci + 1, len(seg)) if isv(seg[k][0])), None) if ci is not None else None
        if vi is not None and not any(isv(t) for t, _ in seg[:ci]):
            c = int((int(seg[vi][1] * spf) - PAD - 160) * sr / 16000)
            if c >= int(0.08 * sr):
                z = y[:c].copy(); fo = int(0.03 * sr); z[-fo:] *= np.linspace(1, 0, fo)
                seg2, _ = frames(librosa.resample(z, orig_sr=sr, target_sr=16000)); ph2 = " ".join(t for t, _ in seg2)
                if not any(isv(t) for t, _ in seg2) and any(t in ex for t, _ in seg2): sf.write(f"{OUT}/wavs/cq_{f}", z, sr); res = "cut"
        cu_log.write(f"{f}\t{sid}\t{res}\t{ph}\t{ph2}\n"); cu_log.flush(); n[1] += 1
print("scanned stops/ch rows", n[0], "cutdirty weak cuts", n[1])

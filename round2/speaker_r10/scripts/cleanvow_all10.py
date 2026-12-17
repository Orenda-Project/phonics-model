"""Run Y data step 1: extend cleanvow10 to EVERY consonant (not only m,n,sh,l,y) and to every flag-250 source (iso, aug, h held, harv, vcaug), and
phone-check the flag-249 VCTK cut-outs so the clean ones can be re-used as flag 250.
For each flag-250 row of a consonant sound: greedy CTC phones (wav2vec2-lv-60-espeak). No vowel heard -> 'keep'. Vowel after the consonant -> cut 10 ms before the vowel onset,
30 ms fade, re-check; 'cut' only if the re-check hears no vowel and still the consonant; otherwise 'drop'. For each flag-249 cut_ row of those sounds: 'cutclean' if no vowel + consonant heard, 'cutnocons' if no vowel and consonant not named, 'cutdirty' if vowel.
Stops (p b t d ck g j ch) are left alone: a short release is their sound, and the schwa question there is separate. Vowels untouched.
usage: cleanvow_all10.py META_CSV OUTDIR -> OUTDIR/wavs/cv2_*.wav, OUTDIR/map.tsv (file, sid, action, phones, phones_after)"""
import os, sys, json
KM = os.path.expanduser("~/kamal/phonics-model"); os.environ["HF_HOME"] = KM + "/hf-cache"; os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, torch, soundfile as sf, librosa, huggingface_hub
from transformers import AutoModelForCTC
META, OUT = sys.argv[1], sys.argv[2]; os.makedirs(f"{OUT}/wavs", exist_ok=True)
S = f"{KM}/round2/speaker_r10"; W = f"{S}/data/mix/wavs"
M = "facebook/wav2vec2-lv-60-espeak-cv-ft"; vocab = json.load(open(huggingface_hub.hf_hub_download(M, "vocab.json"))); inv = {v: k for k, v in vocab.items()}
model = AutoModelForCTC.from_pretrained(M).eval(); torch.set_num_threads(int(os.environ.get("THREADS", "4")))
EXP = {"cons-m": "m", "cons-n": "n", "digraph-ng": "ŋ n", "cons-l": "l", "cons-r": "ɹ r", "cons-f": "f", "cons-s": "s", "digraph-sh": "ʃ", "digraph-th-quiet": "θ",
       "cons-v": "v", "cons-z": "z", "digraph-zh": "ʒ", "digraph-th-voiced": "ð", "cons-y": "j", "cons-w": "w", "cons-h": "h", "extra-qu": "k kw w", "extra-x": "k s ks"}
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
SH, NS = int(os.environ.get("SHARD", "0")), int(os.environ.get("NSHARD", "1")); MP = f"{OUT}/map{SH}.tsv"; open(MP, "a").close()
log = open(MP, "a"); done = {l.split("\t")[0] for l in open(MP)}
n = {}
def bump(k): n[k] = n.get(k, 0) + 1
for i, l in enumerate(open(META)):
    f, spk, p = l.rstrip("\n").split("|"); sid, fl = sid_of(p)
    if sid not in EXP or f in done or i % NS != SH: continue
    pre = f.split("_")[0]
    if pre not in ("iso", "aug", "h", "harv", "vcaug", "cv", "cut"): continue
    ex = EXP[sid].split()
    if pre == "cv": log.write(f"{f}\t{sid}\tkeep_cv\t\t\n"); bump("keep_cv"); continue  # already cut + verified by cleanvow10
    y, sr = rd(f); y16 = librosa.resample(y, orig_sr=sr, target_sr=16000); seg, spf = frames(y16); ph = " ".join(t for t, _ in seg)
    ci = next((k for k, (t, _) in enumerate(seg) if t in ex), None); hv = any(isv(t) for t, _ in seg)
    if pre == "cut":
        a = "cutdirty" if hv else ("cutclean" if ci is not None else "cutnocons"); log.write(f"{f}\t{sid}\t{a}\t{ph}\t\n"); bump(a); continue
    if not hv and ci is not None: a = "keep"
    elif not hv: a = "keep_nocons"   # nothing heard as a vowel; consonant not named (phone model often does not name an isolated consonant): kept, not proof of a bad clip
    else:
        a = "drop"; vi = next((k for k in range(ci + 1, len(seg)) if isv(seg[k][0])), None) if ci is not None else None
        if vi is not None and not any(isv(t) for t, _ in seg[:ci]):
            c = int((int(seg[vi][1] * spf) - PAD - 160) * sr / 16000)
            if c >= int(0.08 * sr):
                z = y[:c].copy(); fo = int(0.03 * sr); z[-fo:] *= np.linspace(1, 0, fo)
                seg2, _ = frames(librosa.resample(z, orig_sr=sr, target_sr=16000)); ph2 = " ".join(t for t, _ in seg2)
                if not any(isv(t) for t, _ in seg2) and any(t in ex for t, _ in seg2):
                    sf.write(f"{OUT}/wavs/cv2_{f}", z, sr); a = "cut"; log.write(f"{f}\t{sid}\tcut\t{ph}\t{ph2}\n"); bump(a); continue
    log.write(f"{f}\t{sid}\t{a}\t{ph}\t\n"); bump(a)
    if len(n) and sum(n.values()) % 50 == 0: log.flush(); print(i, n, flush=True)
log.flush(); print(n)

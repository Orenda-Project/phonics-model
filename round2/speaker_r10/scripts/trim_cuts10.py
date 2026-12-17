"""Run Y2 data: trim the trailing vowel off flag-249 VCTK cut-outs of l, y, ng, r, w, zh, th-quiet, th-voiced where phonrec heard one (action cutdirty in data/mix/cleanvowY/map*.tsv).
CTC frame timing (wav2vec2-lv-60-espeak): cut 20 ms BEFORE the first vowel frame after a non-vowel part, 10 ms fade-out, need >= 80 ms left; re-run the phone model on the trimmed clip.
Keep only if it now hears the consonant with no vowel ('trim_cons') or hears nothing at all but the clip still has energy (rms >= 5% of the original's peak; 'trim_nothing'). Everything else 'drop'.
usage: trim_cuts10.py OUTDIR  -> OUTDIR/wavs/cv3_*.wav, OUTDIR/trim.tsv (file, sid, action, phones, phones_after, ms_kept)"""
import os, sys, json, glob
KM = os.path.expanduser("~/kamal/phonics-model"); os.environ["HF_HOME"] = KM + "/hf-cache"; os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, torch, soundfile as sf, librosa, huggingface_hub
from transformers import AutoModelForCTC
OUT = sys.argv[1]; os.makedirs(f"{OUT}/wavs", exist_ok=True)
S = f"{KM}/round2/speaker_r10"; W = f"{S}/data/mix/wavs"
M = "facebook/wav2vec2-lv-60-espeak-cv-ft"; vocab = json.load(open(huggingface_hub.hf_hub_download(M, "vocab.json"))); inv = {v: k for k, v in vocab.items()}
model = AutoModelForCTC.from_pretrained(M).eval(); torch.set_num_threads(int(os.environ.get("THREADS", "3")))
EXP = {"cons-l": "l", "cons-y": "j", "digraph-ng": "ŋ n", "cons-r": "ɹ r", "cons-w": "w", "digraph-zh": "ʒ", "digraph-th-quiet": "θ", "digraph-th-voiced": "ð"}
V = set("aeiouɑɐəɛɪʊʌɔæɒʉøɜɯɤœɨ"); isv = lambda t: any(c in V for c in t); PAD = 3200
def frames(y16):
    x = np.concatenate([np.zeros(PAD, "float32"), y16, np.zeros(PAD, "float32")]); x = (x - x.mean()) / (x.std() + 1e-7)
    with torch.no_grad(): a = model(torch.from_numpy(x)[None]).logits[0].argmax(-1).tolist()
    seg, prev = [], None
    for i, t in enumerate(a):
        if t != prev and inv[t] not in ("<pad>", "<s>", "</s>", "<unk>"): seg.append((inv[t], i))
        prev = t
    return seg, len(x) / len(a)
todo = []
for f in glob.glob(f"{S}/data/mix/cleanvowY/map*.tsv"):
    for l in open(f):
        t = l.rstrip("\n").split("\t")
        if t[2] == "cutdirty" and t[1] in EXP: todo.append((t[0], t[1], t[3]))
log = open(f"{OUT}/trim.tsv", "w"); n = {}
for f, sid, ph in sorted(todo):
    y, sr = sf.read(f"{W}/{f}", dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    seg, spf = frames(librosa.resample(y, orig_sr=sr, target_sr=16000)); ex = EXP[sid].split(); a = "drop_novowel_pos"; ph2 = ""; kept = 0
    vi = next((k for k, (t, _) in enumerate(seg) if isv(t)), None)
    if vi is not None and vi > 0:   # something before the first vowel
        c = int((int(seg[vi][1] * spf) - PAD) * sr / 16000) - int(0.02 * sr)
        if c >= int(0.08 * sr):
            z = y[:c].copy(); fo = int(0.01 * sr); z[-fo:] *= np.linspace(1, 0, fo)
            seg2, _ = frames(librosa.resample(z, orig_sr=sr, target_sr=16000)); ph2 = " ".join(t for t, _ in seg2); kept = int(1000 * c / sr)
            if any(isv(t) for t, _ in seg2): a = "drop_vowel_left"
            elif any(t in ex for t, _ in seg2): a = "trim_cons"
            elif not seg2 and np.sqrt((z ** 2).mean()) >= 0.05 * np.abs(y).max(): a = "trim_nothing"
            else: a = "drop_wrong_phone"
            if a.startswith("trim"): sf.write(f"{OUT}/wavs/cv3_{f}", z, sr)
        else: a = "drop_short"
    n.setdefault(sid, {}); n[sid][a] = n[sid].get(a, 0) + 1
    log.write(f"{f}\t{sid}\t{a}\t{ph}\t{ph2}\t{kept}\n")
log.close()
for s in sorted(n): print(s, n[s])

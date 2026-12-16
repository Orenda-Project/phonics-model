"""Independent phone critic: greedy CTC phones from facebook/wav2vec2-lv-60-espeak-cv-ft (already in hf-cache; not used to train or pick).
Shows what a phone recogniser hears in each isolated-sound clip, e.g. m -> "m" good, "mɐ" = added vowel.
usage: phonrec10.py DIR [DIR2 ...]  (DIR holds <sid>.wav)  -> sid<TAB>phones per DIR; writes DIR/phonrec.tsv"""
import os, sys, json, glob
KM = os.path.expanduser("~/kamal/phonics-model"); os.environ["HF_HOME"] = KM + "/hf-cache"; os.environ["HF_HUB_OFFLINE"] = "1"
import numpy as np, torch, soundfile as sf, librosa, huggingface_hub
from transformers import AutoModelForCTC
M = "facebook/wav2vec2-lv-60-espeak-cv-ft"
vocab = json.load(open(huggingface_hub.hf_hub_download(M, "vocab.json"))); inv = {v: k for k, v in vocab.items()}
model = AutoModelForCTC.from_pretrained(M).eval(); torch.set_num_threads(4)
def phones(p):
    y, sr = sf.read(p, dtype="float32"); y = y.mean(1) if y.ndim > 1 else y
    y = librosa.resample(y, orig_sr=sr, target_sr=16000); y = np.concatenate([np.zeros(3200, "float32"), y, np.zeros(3200, "float32")])
    y = (y - y.mean()) / (y.std() + 1e-7)
    with torch.no_grad(): ids = model(torch.from_numpy(y)[None]).logits[0].argmax(-1).tolist()
    out, prev = [], None
    for i in ids:
        if i != prev and inv[i] not in ("<pad>", "<s>", "</s>", "<unk>"): out.append(inv[i])
        prev = i
    return " ".join(out)
for D in sys.argv[1:]:
    PAT = os.environ.get("PAT", "*"); rows = [(os.path.basename(p)[:-4], phones(p)) for pat in PAT.split() for p in sorted(glob.glob(f"{D}/{pat}.wav"))]
    open(f"{D}/phonrec.tsv", "w").write("".join(f"{s}\t{ph}\n" for s, ph in rows))
    print("##", D); [print(f"{s:18s} {ph}") for s, ph in rows]

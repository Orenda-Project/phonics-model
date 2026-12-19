"""Phone-recogniser labels (phonrec10 method, same as natural_av_check.py) for correct clips of t2_ph (phone-ised) and their SOURCE T2 clips (clean chk_vc / t1c).
python -I phrec_ph.py  -> t2/ph_labels.tsv : id, stratum, sound, phones, label.  ph_t2_NNNNN <-> t2_NNNNN (checked by spk+ask)."""
import os, sys, json, pickle, csv, numpy as np
KM = os.path.expanduser("~/kamal/phonics-model"); os.environ["HF_HOME"] = KM + "/hf-cache"; os.environ["HF_HUB_OFFLINE"] = "1"
import torch, huggingface_hub
from transformers import AutoModelForCTC
R = KM + "/round2"; V9 = R + "/listener_v9"; torch.set_num_threads(4)
M = "facebook/wav2vec2-lv-60-espeak-cv-ft"; vocab = json.load(open(huggingface_hub.hf_hub_download(M, "vocab.json"))); inv = {v: k for k, v in vocab.items()}; model = AutoModelForCTC.from_pretrained(M).eval()
def phones(y):
    y = np.concatenate([np.zeros(3200, "float32"), np.asarray(y, "float32"), np.zeros(3200, "float32")]); y = (y - y.mean()) / (y.std() + 1e-7)
    with torch.no_grad(): ids = model(torch.from_numpy(y)[None]).logits[0].argmax(-1).tolist()
    out, prev = [], None
    for i in ids:
        if i != prev and inv[i] not in ("<pad>", "<s>", "</s>", "<unk>"): out.append(inv[i])
        prev = i
    return out
VOW = set("aeiouɐəɛɪʊɔɑæɜɨʌøyɒʉɚɤɯɵœ")
def isv(p): return any(c in VOW for c in p.replace("ː", "")) and not p.startswith(("j", "w"))
TG = {"stop-p": "p b", "stop-b": "p b", "stop-t": "t d ʈ ɖ", "stop-d": "t d ʈ ɖ", "stop-ck": "k ɡ g q", "stop-g": "k ɡ g q", "stop-j": "dʒ d͡ʒ ʤ tʃ ʒ", "digraph-ch": "tʃ t͡ʃ ʧ ʃ",
      "cons-w": "w ʋ", "cons-y": "j", "extra-qu": "k w", "extra-x": "k", "cons-f": "f v", "cons-s": "s z", "digraph-sh": "ʃ ɕ", "digraph-th-quiet": "θ f s", "cons-v": "v f",
      "cons-z": "z s", "digraph-th-voiced": "ð d z", "digraph-zh": "ʒ ʃ", "cons-h": "h ħ x", "cons-m": "m", "cons-n": "n ŋ", "digraph-ng": "ŋ n", "cons-l": "l ɫ", "cons-r": "ɹ r ɾ ɻ"}
def label(sound, ph):
    toks = ph.split(); tg = TG[sound].split(); k = next((i for i, t in enumerate(toks) if any(t.startswith(g) for g in tg)), None); anyv = any(isv(t) for t in toks)
    if k is None: return "NOTARGET_VOWEL" if anyv else "NOTARGET_NOVOWEL"
    return "VOWEL" if any(isv(t) for t in toks[k + 1:]) else "CLEAN"
SIDS = json.load(open(R + "/listener_v7/export/sids.json")); T = V9 + "/t2"
man = {r["id"]: r for r in csv.DictReader(open(T + "/T2_MANIFEST.tsv"), delimiter="\t")}
t2 = {r["id"]: r for r in pickle.load(open(T + "/t2_rows.pkl", "rb"))}
ph = pickle.load(open(T + "/t2_ph_rows.pkl", "rb"))
out = open(T + "/ph_labels.tsv", "w"); n = 0
for r in ph:
    if not (r["correct"] and r["type"] == "pos"): continue
    sound = SIDS[r["ask"]]; src = r["id"].replace("ph_t2_", "t2_"); s = t2[src]
    assert s["spk"] == r["spk"] and s["ask"] == r["ask"] and s["type"] == "pos", (r["id"], src)
    for kind, w in (("src", s["wave"]), ("ph", r["wave"])):
        p = " ".join(phones(w)); out.write("\t".join([r["id"], r["stratum"], kind, sound, p, label(sound, p) if sound in TG else "NA"]) + "\n"); n += 1
    out.flush()
print("done", n)

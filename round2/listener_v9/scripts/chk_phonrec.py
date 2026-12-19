"""Do the 'correct' Chaski (T2 chk) consonant clips that the AV detector flags really end in a vowel?  (2026-12-19)
Independent critic = phonrec10's wav2vec2 espeak CTC (not used to train or pick the detector).  Waves are read from the frozen T2 pickle in memory; nothing is written but phone strings.
usage: python -I chk_phonrec.py DETECTOR D   -> shares by group; writes listener_v9/t2/chk_phonrec_DETECTOR.tsv (row id, flagged, phones)"""
import os, sys, json, pickle, numpy as np
KM = os.path.expanduser("~/kamal/phonics-model"); os.environ["HF_HOME"] = KM + "/hf-cache"; os.environ["HF_HUB_OFFLINE"] = "1"
import torch, huggingface_hub
from transformers import AutoModelForCTC
R = KM + "/round2"; V9 = R + "/listener_v9"; det, d = sys.argv[1], float(sys.argv[2]); torch.set_num_threads(4)
M = "facebook/wav2vec2-lv-60-espeak-cv-ft"; vocab = json.load(open(huggingface_hub.hf_hub_download(M, "vocab.json"))); inv = {v: k for k, v in vocab.items()}; model = AutoModelForCTC.from_pretrained(M).eval()
def phones(y):
    y = np.concatenate([np.zeros(3200, "float32"), np.asarray(y, "float32"), np.zeros(3200, "float32")]); y = (y - y.mean()) / (y.std() + 1e-7)
    with torch.no_grad(): ids = model(torch.from_numpy(y)[None]).logits[0].argmax(-1).tolist()
    out, prev = [], None
    for i in ids:
        if i != prev and inv[i] not in ("<pad>", "<s>", "</s>", "<unk>"): out.append(inv[i])
        prev = i
    return out
VOW = set("aeiouɐəɛɪʊɔɑæɜɨʌøyɒ"); 
def isv(p): return any(c in VOW for c in p.replace("ː", "")) and not p.startswith(("j", "w"))   # j/w glides are consonants here
rows = pickle.load(open(V9 + "/t2/t2_rows.pkl", "rb")); SIDS = json.load(open(R + "/listener_v7/export/sids.json")); pv = np.load(f"{V9}/t2/preds/AV_{det}__t2.npz")["pv"]
sel = [i for i, r in enumerate(rows) if r["stratum"] == os.environ.get("STRATUM", "chk") and r["type"] in ("pos", "AV", "SCHWA") and SIDS[r["ask"]].startswith(("stop", "cons", "digraph", "extra"))]
res = {}; out = open(f"{V9}/t2/chk_phonrec_{det}_{os.environ.get("STRATUM", "chk")}.tsv", "w")
for i in sel:
    r = rows[i]; ph = phones(r["wave"]); tail = ph[-1] if ph else ""; ends_v = bool(ph) and isv(tail); any_v = any(isv(p) for p in ph)
    res[i] = (r["type"], pv[i] >= d, ends_v, any_v, len(ph)); out.write(f"{r['id']}\t{r['type']}\t{int(pv[i]>=d)}\t{' '.join(ph)}\n")
print("chk consonant clips by group: n, share whose LAST phone is a vowel, share with any vowel, mean #phones")
for t in ("pos", "AV", "SCHWA"):
    for fl in (True, False):
        v = [x for x in res.values() if x[0] == t and x[1] == fl]
        if v: print(f"  {t:6s} detector-flagged={fl!s:5s} n={len(v):3d}  ends-in-vowel {100*np.mean([x[2] for x in v]):5.1f}%  any-vowel {100*np.mean([x[3] for x in v]):5.1f}%  phones {np.mean([x[4] for x in v]):.1f}")

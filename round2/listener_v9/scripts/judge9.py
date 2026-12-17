"""Phone-recogniser judge (CPU, few threads): facebook/wav2vec2-lv-60-espeak-cv-ft CTC posteriors as a listener.  For a clip and a requested sound:
   e = max over frames of the summed posterior of the expected phone token(s)  (qu / x: the weaker of their two parts)
   consonant asks: score = e - (max over frames of the summed posterior of any vowel token)   (an added vowel "m aː" is rejected)
   vowel asks:     score = e - (max over frames of any other non-blank token)
 pc = (score + 1) / 2 for every row of pairs7.pkl (same rows, same test sets as the tiny listeners); top1 = argmax of the 47 scores.
 Writes preds/pairs_phonjudge.npz in the format calibrate7.py reads, so thresholds come from val speakers only, exactly like F / X1.
 usage: nice -n 10 python -I judge9.py [threads=3]"""
import os, sys, json, pickle, hashlib, time
KM = os.path.expanduser("~/kamal/phonics-model"); os.environ["HF_HOME"] = KM + "/hf-cache"; os.environ["HF_HUB_OFFLINE"] = "1"; V7 = KM + "/round2/listener_v7"
import numpy as np, torch, huggingface_hub
from transformers import AutoModelForCTC
sys.path.insert(0, KM + "/round2/listener_v4/scripts"); from v4lib import SIDS
torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
M = "facebook/wav2vec2-lv-60-espeak-cv-ft"; vocab = json.load(open(huggingface_hub.hf_hub_download(M, "vocab.json"))); model = AutoModelForCTC.from_pretrained(M).eval()
SPECIAL = {"<pad>", "<s>", "</s>", "<unk>"}; NT = len(vocab)
EXP = {"stop-p": [["p", "pʰ", "ph"]], "stop-b": [["b"]], "stop-t": [["t", "tʰ", "t̪", "th"]], "stop-d": [["d"]], "stop-ck": [["k", "kʰ", "kh"]], "stop-g": [["ɡ"]], "stop-j": [["dʒ"]], "digraph-ch": [["tʃ"]],
       "cons-w": [["w"]], "cons-y": [["j"]], "extra-qu": [["k", "kʰ"], ["w"]], "extra-x": [["k", "kʰ"], ["s"]], "cons-f": [["f"]], "cons-s": [["s", "s̪"]], "digraph-sh": [["ʃ"]], "digraph-th-quiet": [["θ"]],
       "cons-v": [["v"]], "cons-z": [["z"]], "digraph-th-voiced": [["ð"]], "digraph-zh": [["ʒ"]], "cons-h": [["h"]], "cons-m": [["m"]], "cons-n": [["n"]], "digraph-ng": [["ŋ"]], "cons-l": [["l", "ɫ"]],
       "cons-r": [["ɹ", "r", "ɻ"]], "short-a": [["æ", "a"]], "short-e": [["e", "ɛ"]], "short-i": [["ɪ", "ᵻ"]], "short-o": [["ɒ", "ɑ", "ɔ"]], "short-u": [["ʌ", "ɐ"]], "short-oo": [["ʊ"]], "long-a": [["eɪ", "ei"]],
       "long-e": [["iː", "i"]], "long-i": [["aɪ"]], "long-o": [["əʊ", "oʊ"]], "long-oo": [["uː", "u"]], "aw-au": [["ɔː", "ɔ"]], "oi-oy": [["ɔɪ"]], "ow-ou": [["aʊ"]], "r-ar": [["ɑː", "ɑ", "ɑɹ"]],
       "r-or": [["ɔː", "ɔ", "ɔɹ"]], "r-er": [["ɜː", "ɝ", "ɜ", "ɚ"]], "r-ear": [["ɪə", "ɪɹ", "iə"]], "r-air": [["eə", "ɛɹ"]], "schwa": [["ə", "ɐ"]], "r-ure": [["ʊə", "ʊɹ"]]}
V = set("aeiouɑɐəɛɪʊʌɔæɒʉøɜɯɤœɨɝɚᵻ"); vow = np.zeros(NT, bool)
for t, i in vocab.items():
    if t not in SPECIAL and any(c in V for c in t): vow[i] = True
pad = vocab["<pad>"]; ID = {s: [[vocab[t] for t in g if t in vocab] for g in EXP[s]] for s in SIDS}
CONS = {s for s in SIDS if s.startswith(("stop", "cons", "digraph", "extra"))}
def scores(post):   # post [T, NT] -> 47 scores
    mx_all = post.copy(); mx_all[:, pad] = 0
    for t, i in vocab.items():
        if t in SPECIAL: mx_all[:, i] = 0
    vmax = float((post[:, vow]).sum(1).max()) if vow.any() else 0.0; out = np.zeros(47, np.float32)
    for k, s in enumerate(SIDS):
        parts = ID[s]; e = min(float(post[:, g].sum(1).max()) if g else 0.0 for g in parts); allexp = [i for g in parts for i in g]
        if s in CONS: pen = float(post[:, vow].sum(1).max()) if True else vmax
        else: m = mx_all.copy(); m[:, allexp] = 0; pen = float(m.max())
        out[k] = e - pen
    return out
rows = pickle.load(open(V7 + "/work/pairs7.pkl", "rb")); n = len(rows); cache = {}; S = np.zeros((n, 47), np.float32); t0 = time.time()
for r_, r in enumerate(rows):
    w = np.asarray(r["wave"], np.float32); h = hashlib.md5(w.tobytes()).hexdigest()
    if h not in cache:
        y = np.concatenate([np.zeros(3200, np.float32), w, np.zeros(3200, np.float32)]); y = (y - y.mean()) / (y.std() + 1e-7)
        with torch.no_grad(): post = torch.softmax(model(torch.from_numpy(y)[None]).logits[0], -1).numpy()
        cache[h] = scores(post)
    S[r_] = cache[h]
    if r_ % 500 == 0: print(r_, n, len(cache), round(time.time() - t0), "s", flush=True)
ask = np.array([r["ask"] for r in rows]); pc = (S[np.arange(n), ask] + 1) / 2; top1 = S.argmax(1)
os.makedirs(V7 + "/preds", exist_ok=True); np.save(V7 + "/preds/phonjudge_scores47.npy", S)
np.savez(V7 + "/preds/pairs_phonjudge.npz", pc=pc.astype(np.float32), pa=pc.astype(np.float32), top1=top1, nc=np.zeros(n, np.float32)); print("saved", n, len(cache), round(time.time() - t0), "s")

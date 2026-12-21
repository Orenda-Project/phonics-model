"""Gauntlet S (res/cutout) stage 2: CTC forced alignment of the espeak units of each p228 utterance (facebook/wav2vec2-lv-60-espeak-cv-ft, CPU),
same Viterbi as vctk_cuts/scripts/align.py. Also stores the frame posteriors of the aligned tokens for boundary refinement.
usage (.venv-h): cutout_align.py [THREADS]  -> res/cutout/work/align.jsonl"""
import os, sys, json, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ["HF_HUB_OFFLINE"] = "1"
KM = os.path.expanduser("~/kamal/phonics-model"); os.environ["HF_HOME"] = KM + "/hf-cache"
import numpy as np, torch, soundfile as sf, librosa
C = KM + "/round2/speaker_r10/res/cutout"; torch.set_num_threads(int(sys.argv[1]) if len(sys.argv) > 1 else 4)
from transformers import AutoModelForCTC
import huggingface_hub
M = "facebook/wav2vec2-lv-60-espeak-cv-ft"
vocab = json.load(open(huggingface_hub.hf_hub_download(M, "vocab.json"))); model = AutoModelForCTC.from_pretrained(M).eval()
SUB = {"ɪə": ["iə"], "ɐ": ["ɐ"], "ɒː": ["ɒ"], "æː": ["æ"]}
def toks(u):
    if u in vocab: return [u]
    if u in SUB and all(t in vocab for t in SUB[u]): return SUB[u]
    return [c for c in u if c in vocab]
def viterbi(lp, tgt, blank=0):
    T = lp.shape[0]; S = len(tgt); L = 2 * S + 1; lab = np.full(L, blank); lab[1::2] = tgt
    NEG = -1e30; dp = np.full((T, L), NEG); bp = np.zeros((T, L), np.int8); dp[0, 0] = lp[0, blank]
    if L > 1: dp[0, 1] = lp[0, lab[1]]
    skip = np.zeros(L, bool); skip[3::2] = lab[3::2] != lab[1:-2:2]
    for t in range(1, T):
        p = dp[t - 1]; c1 = np.concatenate([[NEG], p[:-1]]); c2 = np.concatenate([[NEG, NEG], p[:-2]]); c2 = np.where(skip, c2, NEG)
        st = np.stack([p, c1, c2]); a = st.argmax(0); dp[t] = st[a, np.arange(L)] + lp[t, lab]; bp[t] = a
    end = L - 1 if L == 1 or dp[T - 1, L - 1] >= dp[T - 1, L - 2] else L - 2
    path = np.zeros(T, int); s = end
    for t in range(T - 1, -1, -1): path[t] = s; s -= int(bp[t, s])
    return path, float(dp[T - 1, end])
out = open(C + "/work/align.jsonl", "a"); done = set()
try:
    for l in open(C + "/work/align.jsonl"): done.add(json.loads(l)["utt"])
except Exception: pass
t0 = time.time(); n = 0
for l in open(C + "/work/phones.jsonl"):
    r = json.loads(l)
    if r["utt"] in done: continue
    y, sr = sf.read(f"{C}/src/{r['utt']}.wav", dtype="float32"); y16 = librosa.resample(y, orig_sr=sr, target_sr=16000); x = (y16 - y16.mean()) / (y16.std() + 1e-7)
    with torch.inference_mode(): lp = model(torch.tensor(x)[None]).logits.log_softmax(-1)[0].numpy().astype(np.float64)
    seq = []; owner = []
    for wi, w in enumerate(r["words"]):
        for ui, u in enumerate(w["units"]):
            for t in toks(u["u"]): seq.append(vocab[t]); owner.append((wi, ui))
    T = lp.shape[0]
    if len(seq) + 1 >= T or not seq: continue
    path, score = viterbi(lp, np.array(seq)); first = {}; last = {}
    for t, s in enumerate(path):
        if s % 2 == 1: k = (s - 1) // 2; first.setdefault(k, t); last[k] = t
    units = {}
    for k, (wi, ui) in enumerate(owner):
        if k not in first: continue
        a, b = first[k], last[k]; pk = float(np.exp(lp[a:b + 1, seq[k]].max()))
        d = units.setdefault((wi, ui), dict(wi=wi, ui=ui, a=a, b=b, conf=pk)); d["a"] = min(d["a"], a); d["b"] = max(d["b"], b); d["conf"] = min(d["conf"], pk)
    out.write(json.dumps(dict(utt=r["utt"], nfr=T, dur=len(y) / sr, score=score / len(seq), units=sorted(units.values(), key=lambda d: (d["wi"], d["ui"])))) + "\n"); out.flush(); n += 1
    if n % 25 == 0: print(n, f"{(time.time()-t0)/n:.2f}s/utt", flush=True)
print("done", n, f"{time.time()-t0:.0f}s", flush=True)

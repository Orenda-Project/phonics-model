"""Stage 2: CPU forced alignment of espeak phone units to VCTK audio with the wav2vec2 phoneme-CTC model
facebook/wav2vec2-lv-60-espeak-cv-ft (already in hf-cache). Own numpy CTC Viterbi (no torchaudio dependency).
usage: align.py PHONES.jsonl OUT.jsonl [THREADS] [SHARD/NSHARDS]   (venv-h, CPU only)"""
import os, sys, json, time
os.environ["CUDA_VISIBLE_DEVICES"] = ""; os.environ["HF_HUB_OFFLINE"] = "1"
KM = os.path.expanduser("~/kamal/phonics-model"); os.environ["HF_HOME"] = KM + "/hf-cache"
import numpy as np, torch, soundfile as sf, librosa
thr = int(sys.argv[3]) if len(sys.argv) > 3 else 4; torch.set_num_threads(thr)
shard, nsh = (map(int, sys.argv[4].split("/")) if len(sys.argv) > 4 else (0, 1))
from transformers import AutoModelForCTC
import huggingface_hub
M = "facebook/wav2vec2-lv-60-espeak-cv-ft"
vocab = json.load(open(huggingface_hub.hf_hub_download(M, "vocab.json"))); model = AutoModelForCTC.from_pretrained(M).eval()
WAV = KM + "/round2/speaker_r10/data/mix/wavs"
SUB = {"ɪə": ["iə"], "ɐ": ["ɐ"], "ɒː": ["ɒ"], "æː": ["æ"]}   # model has no ɪə; its 'iə' is the same espeak symbol
def toks(u):
    if u in vocab: return [u]
    if u in SUB and all(t in vocab for t in SUB[u]): return SUB[u]
    t = [c for c in u if c in vocab]
    return t
def viterbi(lp, tgt, blank=0):
    T = lp.shape[0]; S = len(tgt); L = 2 * S + 1
    lab = np.full(L, blank); lab[1::2] = tgt
    NEG = -1e30; dp = np.full((T, L), NEG); bp = np.zeros((T, L), np.int8)
    dp[0, 0] = lp[0, blank]
    if L > 1: dp[0, 1] = lp[0, lab[1]]
    skip = np.zeros(L, bool); skip[3::2] = lab[3::2] != lab[1:-2:2]
    for t in range(1, T):
        p = dp[t - 1]; c0 = p; c1 = np.concatenate([[NEG], p[:-1]]); c2 = np.concatenate([[NEG, NEG], p[:-2]]); c2 = np.where(skip, c2, NEG)
        st = np.stack([c0, c1, c2]); a = st.argmax(0); dp[t] = st[a, np.arange(L)] + lp[t, lab]; bp[t] = a
    end = L - 1 if L == 1 or dp[T - 1, L - 1] >= dp[T - 1, L - 2] else L - 2
    path = np.zeros(T, int); s = end
    for t in range(T - 1, -1, -1):
        path[t] = s; s -= int(bp[t, s])
    return path, float(dp[T - 1, end])
out = open(sys.argv[2], "a"); done = set()
try:
    for l in open(sys.argv[2]): done.add(json.loads(l)["utt"])
except Exception: pass
t0 = time.time(); n = 0
for ln, l in enumerate(open(sys.argv[1])):
    if ln % nsh != shard: continue
    r = json.loads(l)
    if r["utt"] in done: continue
    y, sr = sf.read(f"{WAV}/{r['utt']}.wav", dtype="float32"); y16 = librosa.resample(y, orig_sr=sr, target_sr=16000)
    x = (y16 - y16.mean()) / (y16.std() + 1e-7)
    with torch.inference_mode(): lp = model(torch.tensor(x)[None]).logits.log_softmax(-1)[0].numpy().astype(np.float64)
    seq = []; owner = []   # owner = (word idx, unit idx)
    for wi, w in enumerate(r["words"]):
        for ui, u in enumerate(w["units"]):
            for t in toks(u["u"]): seq.append(vocab[t]); owner.append((wi, ui))
    T = lp.shape[0]
    if len(seq) * 1.0 + 1 >= T: continue
    path, score = viterbi(lp, np.array(seq))
    # path state index s: odd = token (s-1)//2 ; even = blank
    first = {}; last = {}
    for t, s in enumerate(path):
        if s % 2 == 1:
            k = (s - 1) // 2; first.setdefault(k, t); last[k] = t
    units = {}
    for k, (wi, ui) in enumerate(owner):
        a, b = first[k], last[k]; pk = float(np.exp(lp[a:b + 1, seq[k]].max()))
        d = units.setdefault((wi, ui), dict(wi=wi, ui=ui, a=a, b=b, conf=pk, confmin=pk)); d["a"] = min(d["a"], a); d["b"] = max(d["b"], b); d["conf"] = pk if d["conf"] is None else d["conf"]; d["confmin"] = min(d["confmin"], pk)
    seqk = sorted(units.values(), key=lambda d: (d["wi"], d["ui"]))
    out.write(json.dumps(dict(utt=r["utt"], speaker=r["speaker"], nfr=T, dur=len(y) / sr, score=score / max(1, len(seq)), units=seqk)) + "\n"); out.flush(); n += 1
    if n % 10 == 0: print(n, f"{(time.time()-t0)/n:.2f}s/utt", flush=True)
print("done", n, f"{(time.time()-t0):.0f}s", flush=True)

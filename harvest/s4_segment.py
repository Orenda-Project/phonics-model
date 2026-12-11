"""Step 4: energy-VAD segmentation + phone-recogniser scores for every segment 0.12-2.0 s.
(Silero VAD was tried by design but speech VADs drop /s/ /f/ /h/ as noise, so an energy VAD is used.)
usage: python s4_segment.py ID ...   -> segs/ID.json"""
import os, sys, json
os.environ["HF_HOME"] = os.path.expanduser("~/kamal/phonics-model/hf-cache")
import numpy as np, soundfile as sf, torch
SR = 22050; HOP = 220  # 10 ms
M = "facebook/wav2vec2-lv-60-espeak-cv-ft"
_m = None
def recog():
    global _m
    if _m is None:
        from transformers import AutoModelForCTC, Wav2Vec2PhonemeCTCTokenizer
        import huggingface_hub
        v = json.load(open(huggingface_hub.hf_hub_download(M, "vocab.json")))
        _m = (AutoModelForCTC.from_pretrained(M).cuda().eval().half(), {k: i for k, i in v.items()})
    return _m
def phone_scores(y22):
    import librosa
    model, vocab = recog()
    y = librosa.resample(y22, orig_sr=SR, target_sr=16000)
    if len(y) < 2000: return []
    y = (y - y.mean()) / (y.std() + 1e-7)
    with torch.no_grad():
        lg = model(torch.tensor(y)[None].cuda().half()).logits[0].float().softmax(-1).cpu().numpy()
    ids = lg.argmax(-1); inv = {i: t for t, i in vocab.items()}
    dec, prev = [], -1
    for f, i in enumerate(ids):  # greedy CTC decode, with mean posterior per emitted token
        if i != prev and inv[i] not in ("<pad>", "<s>", "</s>", "<unk>"): dec.append([inv[i], float(lg[f, i])])
        prev = i
    return dec
def segment(y):
    n = len(y) // HOP
    env = 20 * np.log10(np.sqrt((y[: n * HOP].reshape(n, HOP) ** 2).mean(1)) + 1e-9)
    ref = np.percentile(env, 97); floor = np.percentile(env, 8)
    thr = max(ref - 38, floor + 10)
    on = env > thr
    segs, i = [], 0
    while i < n:
        if on[i]:
            j = i
            while j < n and (on[j] or (j + 12 < n and on[j:j + 12].any())):  # bridge dips < 120 ms
                j += 1
            segs.append([i, j]); i = j
        else: i += 1
    out = []
    for k, (a, b) in enumerate(segs):
        prev = segs[k - 1][1] if k else 0; nxt = segs[k + 1][0] if k + 1 < len(segs) else n
        out.append({"t0": a * .01, "t1": b * .01, "gap_before": (a - prev) * .01, "gap_after": (nxt - b) * .01,
                    "level_db": float(env[a:b].max() - floor)})
    return out
def main():
    for vid in sys.argv[1:]:
        if not os.path.exists(f"audio/{vid}.wav") or os.path.exists(f"segs/{vid}.json"): continue
        y, sr = sf.read(f"audio/{vid}.wav", dtype="float32"); assert sr == SR
        segs = segment(y)
        for s in segs:
            d = s["t1"] - s["t0"]
            if 0.12 <= d <= 2.0:
                a = max(0, int((s["t0"] - 0.1) * SR)); b = int((s["t1"] + 0.1) * SR)
                s["ph"] = phone_scores(y[a:b])
        os.makedirs("segs", exist_ok=True); json.dump(segs, open(f"segs/{vid}.json", "w"))
        print(vid, len(segs), "segments", sum(1 for s in segs if "ph" in s), "scored")
if __name__ == '__main__': main()

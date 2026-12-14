"""Early-literacy-screening (young children KG-G3, 24 kHz, no speaker ids; competition re-upload, licence doubtful -> INTERNAL ONLY). Correct (score 1.0) sentence_repetition / blending / deletion clips whose expected_text is all in cmudict:
force-align the expected phones (HuBERT phoneme-en CTC), keep phones the recogniser itself heard (edit flag 0, lpr >= -0.7), cut core + 0.10 s context into a stage-1 style pack.
Split by md5 of the filename (70/15/15). NO speaker ids: the same child can be in train and test, so speaker leakage across these splits CANNOT be excluded; do not use these val/test cuts as a held-out child test.
   python -I el_cut.py [--limit N]   (sound-garden-listen venv, GPU)"""
import os, sys, json, re, hashlib, collections, argparse, numpy as np, soundfile as sf, scipy.signal as ss, torch, pandas as pd
KM = os.path.expanduser("~/kamal/phonics-model"); V4S = KM + "/round2/listener_v4/scripts"; W = KM + "/round2/listener_v7/work"
sys.path.insert(0, V4S); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v4lib import ARPA, ARPA_SEQ, PackWriter, SR
from ctc7 import ctc_force_align, greedy_decode, edit_flags
from transformers import AutoProcessor, AutoModelForCTC
import cmudict
ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--minlpr", type=float, default=-0.7); ap.add_argument("--out", default=W + "/elit"); a = ap.parse_args()
ROOT = KM + "/data/kaggle/early-literacy-screening"; PADS = int(0.10 * SR); CAP = {"train": 1500, "val": 250, "test": 250}
m = pd.read_csv(ROOT + "/train_metadata.csv").merge(pd.read_csv(ROOT + "/train_labels.csv"), on="filename"); m = m[(m.score == 1.0) & m.task.isin(["sentence_repetition", "blending", "deletion"])]
bucket = lambda f: (lambda h: "test" if h < .15 else "val" if h < .30 else "train")(int(hashlib.md5(("v7" + f).encode()).hexdigest()[:8], 16) / 16**8)
D = cmudict.dict(); proc = AutoProcessor.from_pretrained("Peacockery/hubert-base-phoneme-en"); model = AutoModelForCTC.from_pretrained("Peacockery/hubert-base-phoneme-en").cuda().eval()
tok = proc.tokenizer; vocab = tok.get_vocab(); blank = tok.pad_token_id; print("vocab", list(vocab)[:70], "blank", blank, flush=True)
def tid(p):
    b = re.sub(r"\d", "", p)
    for c in ([p, p.lower(), b, b.lower(), b.lower() + "0", b + "0"] if p != "AH0" else ["AH0", "ah0", "AH", "ah"]):
        if c in vocab: return vocab[c]
    return None
def prompt_phones(t):
    ws = [x for x in re.sub(r"[^a-z' ]", " ", t.lower()).split()]; return [("AH0" if q.startswith("AH0") else re.sub(r"\d", "", q)) for x in ws for q in D[x][0]]
def lev(x, y):
    d = np.arange(len(y) + 1)
    for i in range(1, len(x) + 1):
        nd = d.copy(); nd[0] = i
        for j in range(1, len(y) + 1): nd[j] = min(d[j] + 1, nd[j - 1] + 1, d[j - 1] + (x[i - 1] != y[j - 1]))
        d = nd
    return d[-1]

Dm = D
ok = lambda t: all(x in Dm for x in re.sub(r"[^a-z' ]", " ", t.lower()).split())
m = m[m.expected_text.map(ok)]; rows = m.to_dict("records")
if a.limit: rows = rows[::max(1, len(rows) // a.limit)][:a.limit]
print(len(rows), "candidate correct clips", collections.Counter(r["task"] for r in rows), flush=True)
w = PackWriter(a.out); cnt = collections.Counter(); percap = collections.Counter(); stat = collections.Counter()
for k, r in enumerate(rows):
    fp = None
    for d in ("train_audio_1", "train_audio_2", "train_audio_3"):
        if os.path.exists(f"{ROOT}/{d}/{r['filename']}"): fp = f"{ROOT}/{d}/{r['filename']}"; break
    if fp is None: stat["missing"] += 1; continue
    a_, sr = sf.read(fp, dtype="float32", always_2d=True); a_ = a_.mean(1); a_ = ss.resample_poly(a_, 16000, sr).astype(np.float32) if sr != 16000 else a_
    if len(a_) < 8000 or len(a_) > 16000 * 30: stat["bad_len"] += 1; continue
    ph = prompt_phones(r["expected_text"]); toks = [tid(p) for p in ph]
    if any(t is None for t in toks): stat["no_tok"] += 1; continue
    x = proc(a_, sampling_rate=16000, return_tensors="pt").input_values.cuda()
    try:
        with torch.inference_mode(): logp = torch.log_softmax(model(x).logits[0].float(), -1).cpu().numpy()
    except RuntimeError: stat["model_err"] += 1; continue
    if len(toks) > logp.shape[0]: stat["too_long"] += 1; continue
    hyp0 = greedy_decode(logp, blank)
    if lev(hyp0, toks) / max(len(toks), 1) > 0.5: stat["prompt_mismatch"] += 1; continue
    first, last, _ = ctc_force_align(logp, toks, blank); nb = logp.copy(); nb[:, blank] = -1e9; topnb = nb.max(1); flags = edit_flags([(t,) for t in toks], hyp0)
    rws = []
    for j in range(len(toks)):
        span_end = (first[j + 1] - 1) if j + 1 < len(toks) and first[j + 1] is not None else logp.shape[0] - 1; s_, e_ = first[j], max(span_end, last[j])
        lpr = float((logp[s_:e_ + 1, toks[j]] - topnb[s_:e_ + 1]).max()); prev_last = last[j - 1] if j > 0 else None; nxt = first[j + 1] if j + 1 < len(toks) else None
        s_t = first[j] if prev_last is None else (prev_last + first[j]) / 2; s_t = max(s_t, first[j] - 4); e_t = last[j] + 1 if nxt is None else (last[j] + nxt) / 2; e_t = min(e_t, last[j] + 5)
        rws.append((lpr, flags[j], s_t * 0.02, (e_t + 1) * 0.02))
    sp = bucket(r["filename"]); stat["utts"] += 1
    for j, p in enumerate(ph):
        for sid, pis in ([(("schwa" if p == "AH0" else ARPA.get(p)), [j])] + ([(ARPA_SEQ.get((ph[j], ph[j + 1])), [j, j + 1])] if j + 1 < len(ph) else [])):
            if not sid: continue
            q = [rws[i] for i in pis]
            if any(z[1] != 0 or z[0] < a.minlpr for z in q): stat["phone_reject"] += 1; continue
            t0, t1 = q[0][2], q[-1][3]; s, e = int(max(0, t0 - 0.01) * SR), int(min(len(a_) / SR, t1 + 0.01) * SR)
            if e - s < 0.04 * SR or e - s > 0.8 * SR: stat["len_reject"] += 1; continue
            if percap[(sp, sid)] >= CAP[sp]: continue
            percap[(sp, sid)] += 1; seg = np.zeros((e - s) + 2 * PADS, np.float32); lo, hi = max(0, s - PADS), min(len(a_), e + PADS); seg[lo - (s - PADS): lo - (s - PADS) + (hi - lo)] = a_[lo:hi]
            w.add(seg, sid=sid, src="early_literacy", spk="el_" + r["filename"][:-4], grp="child", grade=r["grade"], split=sp, core_off=PADS, core_len=e - s, utt=r["filename"], score=2.0, task=r["task"], lpr=min(z[0] for z in q)); cnt[sp] += 1
    if k % 500 == 0: print(k, dict(stat), dict(cnt), flush=True)
w.close(); print("DONE", dict(stat), dict(cnt)); json.dump(dict(stat=dict(stat), clips=dict(cnt), sounds=len({k[1] for k in percap})), open(a.out + ".stats.json", "w"), indent=1)

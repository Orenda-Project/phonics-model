"""NNCES READ speech: the Kaggle copy has no transcripts, but every child reads the same 9 sentences (+ a counting task) 10 times. Prompt text is recovered by matching a free phone decode to the 9 prompts
(normalised phone edit distance) instead of ASR (ASR on the shared GPU was too slow). Spontaneous speech is NOT used (no transcript, accented child speech).
NNCES children -> phone segments in the SAME pack format as the stage-1 data (so762 / Common Phone): force-align the ASR words (nnces_asr.py) with a phone-CTC model
(HuBERT phoneme-en, the same aligner family as the so762 cut), keep phones the recogniser itself heard as the canonical phone (edit flag 0) with a margin over the best other phone, cut core + 0.10 s context.
Speaker-level split asserted (test 10 children, val 5, train 35, hash order).   python -I nnces_cut.py [--limit N]   (sound-garden-listen venv, GPU)"""
import os, sys, json, re, hashlib, collections, argparse, numpy as np, soundfile as sf, scipy.signal as ss, torch
KM = os.path.expanduser("~/kamal/phonics-model"); SG = os.path.expanduser("~/kamal/sound-garden-listen"); V4S = KM + "/round2/listener_v4/scripts"; W = KM + "/round2/listener_v7/work"
sys.path.insert(0, V4S); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v4lib import ARPA, ARPA_SEQ, PackWriter, SR
from ctc7 import ctc_force_align, greedy_decode, edit_flags
from transformers import AutoProcessor, AutoModelForCTC
import cmudict
ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); ap.add_argument("--minlpr", type=float, default=-0.7); ap.add_argument("--out", default=W + "/nnces"); a = ap.parse_args()
ROOT = KM + "/data/kaggle/nonnative-children-english-speech-nnces-corpus"; PADS = int(0.10 * SR); CAP = 30
import glob
PROMPTS = ["In the winter, when it snows, he slowly takes a short walk in the open air each day.", "Dogs eat bones, Mike likes bikes, Lisa wants a book, Adam plays basketball.", "The students wear the uniform and goes to school daily.",
           "Nature gives us fruits, vegetables and grains to eat.", "You wish to know all about my grandfather. Well, he is nearly ninety three years old with a long beard.", "Nature is as caring as our mother. It's always sweet like her.",
           "I love my family and in the future I want to make my family proud.", "The nature is very attractive and full of my favorite green color.", "I don't have time to go with you. I'm playing cricket."]
files = sorted(glob.glob(ROOT + "/Read_Speech_Data/*/*/*/*/*/*.wav")); print(len(files), "read-speech files", flush=True)
asr = []
for p in files:
    rel = os.path.relpath(p, ROOT); parts = rel.split("/"); asr.append(dict(rel=rel, spk=parts[4], age=int(parts[2][:-1]), kind="Read"))
if a.limit: asr = asr[::max(1, len(asr) // a.limit)][:a.limit]
spks = sorted({r["spk"] for r in asr}, key=lambda s: hashlib.md5(("v7" + s).encode()).hexdigest()); n = len(spks); SPLIT = {s: ("test" if i < round(n * .2) else "val" if i < round(n * .3) else "train") for i, s in enumerate(spks)}
sp = collections.defaultdict(set)
for s, v in SPLIT.items(): sp[v].add(s)
assert not (sp["train"] & sp["val"] or sp["train"] & sp["test"] or sp["val"] & sp["test"]); print({k: len(v) for k, v in sp.items()}, flush=True)
D = cmudict.dict(); proc = AutoProcessor.from_pretrained("Peacockery/hubert-base-phoneme-en"); model = AutoModelForCTC.from_pretrained("Peacockery/hubert-base-phoneme-en").cuda().eval()
tok = proc.tokenizer; vocab = tok.get_vocab(); blank = tok.pad_token_id; print("vocab", list(vocab)[:70], "blank", blank, flush=True)
def tid(p):
    b = re.sub(r"\d", "", p)
    for c in ([p, p.lower(), b, b.lower(), b.lower() + "0", b + "0"] if p != "AH0" else ["AH0", "ah0", "AH", "ah"]):
        if c in vocab: return vocab[c]
    return None
def prompt_phones(t):
    ws = [x for x in re.sub(r"[^a-z' ]", " ", t.lower()).split()]; return [("AH0" if q.startswith("AH0") else re.sub(r"\d", "", q)) for x in ws for q in D[x][0]]
PP = [prompt_phones(t) for t in PROMPTS]; PT = [[tid(p) for p in pp] for pp in PP]; assert all(t is not None for pt in PT for t in pt)
def lev(x, y):
    d = np.arange(len(y) + 1)
    for i in range(1, len(x) + 1):
        nd = d.copy(); nd[0] = i
        for j in range(1, len(y) + 1): nd[j] = min(d[j] + 1, nd[j - 1] + 1, d[j - 1] + (x[i - 1] != y[j - 1]))
        d = nd
    return d[-1]
w = PackWriter(a.out); cnt = collections.Counter(); percap = collections.Counter(); stat = collections.Counter(); phones_seen = collections.Counter()
for k, r in enumerate(asr):
    a_, sr = sf.read(ROOT + "/" + r["rel"], dtype="float32", always_2d=True); a_ = a_.mean(1); a_ = ss.resample_poly(a_, 16000, sr).astype(np.float32) if sr != 16000 else a_
    if len(a_) < 24000 or len(a_) > 16000 * 45: stat["bad_len"] += 1; continue
    x = proc(a_, sampling_rate=16000, return_tensors="pt").input_values.cuda()
    try:
        with torch.inference_mode(): logp = torch.log_softmax(model(x).logits[0].float(), -1).cpu().numpy()
    except RuntimeError: stat["model_err"] += 1; continue
    hyp0 = greedy_decode(logp, blank); dist = [lev(hyp0, pt) / max(len(pt), 1) for pt in PT]; pi = int(np.argmin(dist))
    srt = sorted(dist)
    if dist[pi] > 0.6 or srt[1] - srt[0] < 0.08 or len(hyp0) < 12: stat["no_prompt_match"] += 1; continue
    stat[f"prompt{pi}"] += 1; ph = PP[pi]; toks = PT[pi]
    if len(toks) > logp.shape[0]: stat["too_long"] += 1; continue
    first, last, _ = ctc_force_align(logp, toks, blank); nb = logp.copy(); nb[:, blank] = -1e9; topnb = nb.max(1); hyp = greedy_decode(logp, blank); flags = edit_flags([(t,) for t in toks], hyp)
    rows = []
    for j in range(len(toks)):
        span_end = (first[j + 1] - 1) if j + 1 < len(toks) and first[j + 1] is not None else logp.shape[0] - 1; s_, e_ = first[j], max(span_end, last[j])
        lpr = float((logp[s_:e_ + 1, toks[j]] - topnb[s_:e_ + 1]).max()); prev_last = last[j - 1] if j > 0 else None; nxt = first[j + 1] if j + 1 < len(toks) else None
        s_t = first[j] if prev_last is None else (prev_last + first[j]) / 2; s_t = max(s_t, first[j] - 4); e_t = last[j] + 1 if nxt is None else (last[j] + nxt) / 2; e_t = min(e_t, last[j] + 5)
        rows.append((lpr, flags[j], s_t * 0.02, (e_t + 1) * 0.02))
    stat["utts"] += 1; spk = "nn_" + r["spk"]
    for j, p in enumerate(ph):
        for sid, pis in ([(("schwa" if p == "AH0" else ARPA.get(p)), [j])] + ([(ARPA_SEQ.get((ph[j], ph[j + 1])), [j, j + 1])] if j + 1 < len(ph) else [])):
            if not sid: continue
            q = [rows[i] for i in pis]; phones_seen[sid] += 1
            if any(z[1] != 0 or z[0] < a.minlpr for z in q): stat["phone_reject"] += 1; continue
            t0, t1 = q[0][2], q[-1][3]; s, e = int(max(0, t0 - 0.01) * SR), int(min(len(a_) / SR, t1 + 0.01) * SR)
            if e - s < 0.04 * SR or e - s > 0.8 * SR: stat["len_reject"] += 1; continue
            if percap[(spk, sid)] >= CAP: continue
            percap[(spk, sid)] += 1; seg = np.zeros((e - s) + 2 * PADS, np.float32); lo, hi = max(0, s - PADS), min(len(a_), e + PADS); seg[lo - (s - PADS): lo - (s - PADS) + (hi - lo)] = a_[lo:hi]
            w.add(seg, sid=sid, src="nnces", spk=spk, grp="child", age=r["age"], split=SPLIT[r["spk"]], core_off=PADS, core_len=e - s, utt=r["rel"], score=2.0, kind=r["kind"], lpr=min(z[0] for z in q))
            cnt[(SPLIT[r["spk"]])] += 1
    if k % 200 == 0: print(k, dict(stat), dict(cnt), flush=True)
w.close(); print("DONE", dict(stat), dict(cnt)); json.dump(dict(stat=dict(stat), clips=dict(cnt), per_sound={s: c for s, c in collections.Counter({k[1]: 0 for k in percap}).items()}, seen=dict(phones_seen), kept=dict(collections.Counter(k[1] for k in percap.elements())), speakers=SPLIT), open(a.out + ".stats.json", "w"), indent=1)

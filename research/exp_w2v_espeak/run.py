import os, sys, json, numpy as np, torch
os.environ["CUDA_VISIBLE_DEVICES"] = ""; torch.set_num_threads(4)
KM = os.path.expanduser("~/kamal/phonics-model"); os.environ["HF_HOME"] = KM + "/hf-cache"
V6 = KM + "/round2/listener_v6"
sys.path.insert(0, V6 + "/scripts"); sys.path.insert(0, V6 + "/export")
from lib6 import prep, load16, SIDS, S2I
from scorer import load_scorer
from transformers import AutoModelForCTC
import huggingface_hub, librosa, soundfile as sf
M = "facebook/wav2vec2-lv-60-espeak-cv-ft"
vocab = json.load(open(huggingface_hub.hf_hub_download(M, "vocab.json")))
model = AutoModelForCTC.from_pretrained(M).eval()
T = {"stop-p":[["p"]],"stop-b":[["b"]],"stop-t":[["t"]],"stop-d":[["d"]],"stop-ck":[["k"]],"stop-g":[["ɡ"]],"stop-j":[["dʒ"]],"digraph-ch":[["tʃ"]],
"cons-w":[["w"]],"cons-y":[["j"]],"extra-qu":[["k","w"]],"extra-x":[["k","s"]],"cons-f":[["f"]],"cons-s":[["s"]],"digraph-sh":[["ʃ"]],"digraph-th-quiet":[["θ"]],
"cons-v":[["v"]],"cons-z":[["z"]],"digraph-th-voiced":[["ð"]],"digraph-zh":[["ʒ"]],"cons-h":[["h"]],"cons-m":[["m"]],"cons-n":[["n"]],"digraph-ng":[["ŋ"]],
"cons-l":[["l"]],"cons-r":[["ɹ"]],"short-a":[["æ"]],"short-e":[["ɛ"]],"short-i":[["ɪ"]],"short-o":[["ɒ"]],"short-u":[["ʌ"]],"short-oo":[["ʊ"]],
"long-a":[["eɪ"]],"long-e":[["iː"]],"long-i":[["aɪ"]],"long-o":[["oʊ"],["əʊ"]],"long-oo":[["uː"]],"aw-au":[["ɔː"]],"oi-oy":[["ɔɪ"]],
"ow-ou":[["aʊ"]],"r-ar":[["ɑː"],["ɑːɹ"]],"r-or":[["ɔː"],["ɔːɹ"]],"r-er":[["ɜː"],["ɚ"]],
"r-ear":[["iə"],["ɪɹ"]],"r-air":[["eə"],["ɛɹ"],["ɛː"]],"schwa":[["ə"]],"r-ure":[["ʊə"],["ʊɹ"]]}
for s, alts in T.items():
    for a in alts:
        for t in a: assert t in vocab, (s, t)
assert set(T) == set(SIDS), set(SIDS) ^ set(T)
CORRECT = {"stop-b","stop-t","stop-d","stop-j","digraph-ch","cons-y","extra-x","cons-m","cons-n","short-a","short-e","short-i","short-o","short-u","short-oo","long-a","long-e","long-i","long-o","long-oo","aw-au","oi-oy","ow-ou","r-ar","r-or","r-er","r-ear","schwa","r-ure"}
assert len(CORRECT) == 29
def espeak_scores(path, sid):
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1: y = y.mean(1)
    if sr != 16000: y = librosa.resample(y, orig_sr=sr, target_sr=16000)
    y = (y - y.mean()) / (y.std() + 1e-7)
    with torch.no_grad(): lp = model(torch.tensor(y)[None]).logits.log_softmax(-1)[0]
    best_path = float(lp.max(-1).values.sum())
    best = -1e9
    for a in T[sid]:
        tg = torch.tensor([vocab[t] for t in a])
        l = -torch.nn.functional.ctc_loss(lp[:, None], tg[None], torch.tensor([lp.shape[0]]), torch.tensor([len(tg)]), blank=vocab["<pad>"], reduction="sum", zero_infinity=True)
        best = max(best, float(l))
    # S1 = log P(target seq); S2 = S1 minus best free path (<=0), comparable across sounds
    return best, best - best_path
sc = load_scorer(V6 + "/export/listener_v6.pt", None, "cpu")
rows = []
for cond, d in (("ref", "ref"), ("A", "x4"), ("B", "pub")):
    for sid in SIDS:
        p = f"{KM}/page_r9b/{d}/{sid}.wav"
        s1, s2 = espeak_scores(p, sid)
        w = prep(load16(p))
        with torch.no_grad(): pc = float(sc.verify(torch.tensor(w)[None], torch.tensor([S2I[sid]]))[0])
        rows.append(dict(cond=cond, sid=sid, ear=int(sid in CORRECT) if cond != "ref" else 1, s1=s1, s2=s2, v6=pc))
        print(rows[-1], flush=True)
json.dump(rows, open(KM + "/exp_w2v_espeak/rows.json", "w"))

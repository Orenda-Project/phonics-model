"""Mel-domain over-smoothing check (80-mel, the space the acoustic model works in). For every sound: the model's predicted log-mel (natural length, voice/method given) against the training clips of the same sound that the model was trained on (same voice+method, split train, items8.pkl).
Per band, std over time of the log-mel (the 'global variance'); report the median over sounds of (model std / training-clip std), both for ALL 80 bands and for the upper half (bands 40-79, 4.7-11 kHz: noise textures), plus
 'fine' = mean abs second difference over time (roughness) ratio.  A ratio well below 1 = the model's mel is flatter than its targets.
 python -I mel_flat_check.py TAG:AC_CKPT:VOICE:METHOD ... (spark .venv-a)  -> prints markdown rows"""
import os, sys, json, pickle, numpy as np, torch
R = os.path.expanduser("~/kamal/phonics-model"); H = f"{R}/round2/speaker_r8"; ST = f"{R}/round2/speaker_tiny"; sys.path.insert(0, ST)
from common import *; from acoustic import Acoustic
dev = "cuda"; d = pickle.load(open(f"{ST}/data/items8.pkl", "rb")); mfe = MelFE().to(dev); nat = json.load(open(f"{ST}/export/final5/natural_lengths.json"))
cache = {}
def tmel(it):
    if id(it) not in cache:
        with torch.no_grad(): cache[id(it)] = mfe(torch.tensor(pad256(it["wav"]))[None].to(dev))[0].cpu().numpy()
    return cache[id(it)]
def stats(M):
    lev = np.log(np.exp(M).sum(0)); act = lev > lev.max() - 3.45   # 30 dB (ln units 3.45)
    if act.sum() < 4: return None
    A = M[:, act]; sd = A.std(1); rough = np.abs(A[:, 2:] - 2 * A[:, 1:-1] + A[:, :-2]).mean() if A.shape[1] > 3 else np.nan
    return sd, rough
for spec in sys.argv[1:]:
    tag, ackp, voice, method = spec.split(":"); ck = torch.load(ackp if ackp.startswith("/") else f"{H}/{ackp}", map_location=dev)
    am = Acoustic(len(ck["sids"]), len(ck["voices"]), len(ck["methods"]), ck["D"], ck["I"], dils=tuple(ck.get("dils", (1, 2, 4, 1, 2, 4))), f0=ck["f0"], glide=ck.get("glide", False)).to(dev); am.load_state_dict(ck["model"]); am.eval(); r_all, r_hi, r_rough = [], [], []
    for s in ck["sids"]:
        fr = 1 + round(nat[s] * SR / HOP)
        with torch.no_grad(): m, _ = am(torch.tensor([[ck["sids"].index(s)]], device=dev), torch.tensor([[fr]], device=dev), torch.tensor([ck["voices"].index(voice)], device=dev), torch.tensor([ck["methods"].index(method)], device=dev))
        pm = (m[0, :NMEL] * ck["SD"] + ck["MU"]).cpu().numpy(); ps = stats(pm)
        tr = [it for it in d["items"] if it["split"] == "train" and it["sid"] == s and it["voice"] == voice and it["method"] == method]
        if not tr or ps is None: continue
        ts = [x for x in (stats(tmel(it)) for it in tr) if x]
        if not ts: continue
        tsd = np.mean([x[0] for x in ts], 0); trough = np.nanmean([x[1] for x in ts])
        r_all.append(float(np.mean(ps[0] / tsd))); r_hi.append(float(np.mean(ps[0][40:] / tsd[40:]))); r_rough.append(float(ps[1] / trough))
    print(f"| {tag} | {voice}/{method} | {len(r_all)} | {np.median(r_all):.2f} | {np.median(r_hi):.2f} | {np.median(r_rough):.2f} |")

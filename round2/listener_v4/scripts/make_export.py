"""package the chosen big model for scorer.py:  python make_export.py RUN_DIR ENC export/   (writes export/listener_v4.pt with config, weights, sids, thresholds) and checks parity with the training-time model."""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from v4lib import *
run, enc, out = sys.argv[1:4]; os.makedirs(out, exist_ok=True)
from model import snapshot, Listener
from transformers import AutoConfig
cfg = AutoConfig.from_pretrained(snapshot(enc)).to_dict()
ev = json.load(open(os.path.join(run, "eval_final.json")))
sd = torch.load(os.path.join(run, "final.pt"), map_location="cpu")
ck = {"enc": enc, "hf_config": cfg, "state": {k: v.half() for k, v in sd.items()}, "sids": SIDS, "t_honest": {float(k): v for k, v in ev["thresholds_val"].items()}, "version": "v4", "run": os.path.basename(run)}
torch.save(ck, os.path.join(out, "listener_v4.pt"))
sys.path.insert(0, V4); from scorer import load_scorer
sc = load_scorer(os.path.join(out, "listener_v4.pt"), None, "cuda"); ref = Listener(enc, pretrained=False, mask_p=0.0).cuda(); ref.load_state_dict(sd); ref.eval()
from evalsets import eval_clips, predict
S, _, _ = eval_clips(); waves = [w for _, w in S["T1"]]
P0 = predict(ref, waves)
with torch.no_grad(): P1 = torch.cat([sc(torch.tensor(w)[None].cuda()).exp().cpu() for w in waves]).numpy()
print("scorer vs training model on T1: max abs prob diff", float(np.abs(P0 - P1).max()), "top1 agree", float((P0.argmax(1) == P1.argmax(1)).mean()))
x = torch.tensor(waves[0])[None].cuda().requires_grad_(True); sc(x)[0, 3].backward(); print("grad flows to waveform:", bool(x.grad.abs().sum() > 0))

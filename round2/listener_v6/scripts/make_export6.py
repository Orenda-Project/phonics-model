"""package the chosen v6 big model + verifier for scorer.py. python make_export6.py RUN_NAME   (writes export/listener_v6.pt)"""
import os, sys, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from lib6 import *
from model import snapshot, Listener
from transformers import AutoConfig
run = sys.argv[1]; out = os.path.join(V6, "export"); os.makedirs(out, exist_ok=True)
cfg = AutoConfig.from_pretrained(snapshot("xlsr")).to_dict(); sd = torch.load(os.path.join(V6, "runs", run, "final.pt"), map_location="cpu")
thr = {}
for tag, fn in (("classifier", f"{run}.p.metrics.json"), ("verifier", f"ver_{run}.pc.metrics.json")):
    p = os.path.join(V6, "preds", fn)
    if os.path.exists(p): thr[tag] = json.load(open(p))["thr"]
vk = torch.load(os.path.join(V6, "runs", run, "verifier.pt"), map_location="cpu")
ck = {"enc": "xlsr", "hf_config": cfg, "state": {k: v.half() for k, v in sd.items()}, "sids": SIDS, "t_honest": {float(k): v for k, v in thr["classifier"].items()}, "t_verifier": {float(k): v for k, v in thr.get("verifier", {}).items()},
      "verifier": {"states": vk["states"], "mu": vk["mu"], "sd": vk["sd"]}, "version": "v6", "run": run}
torch.save(ck, os.path.join(out, "listener_v6.pt")); print("saved", os.path.getsize(os.path.join(out, "listener_v6.pt")) / 1e6, "MB")

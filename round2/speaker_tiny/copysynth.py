"""Diagnostic: real mel -> vocoder (no acoustic model). Gives the vocoder's own ceiling on held-out real clips (val voice never seen).
python copysynth.py --voc ck/voc_ft.pt [--f0]"""
import argparse, os, sys, pickle, numpy as np, torch
sys.path.insert(0, os.path.expanduser("~/kamal/phonics-model/eval"))
import gates
from common import *
ap = argparse.ArgumentParser(); ap.add_argument("--voc", required=True); ap.add_argument("--f0", action="store_true"); a = ap.parse_args()
d = pickle.load(open("data/items.pkl", "rb")); dev = "cuda"
mfe = MelFE().to(dev)
if a.f0:
    from vocf0 import VocoderF0, f0_track
    voc = VocoderF0(harm=torch.load(a.voc, map_location="cpu").get("harm", False)).to(dev)
else: voc = Vocoder().to(dev)
voc.load_state_dict(torch.load(a.voc, map_location=dev)["voc"]); voc.eval()
res = {"voiced_hnr_real": [], "voiced_hnr_copy": [], "floor_real": [], "floor_copy": []}
VOICED = gates.VOICED_CONT | {"cons-v", "cons-z"} | {s for s in d["sids"] if gates.sound_class(s) == "vowel"}
for it in d["items"]:
    if it["split"] != "val" or it["sid"] not in VOICED: continue
    y = pad256(it["wav"]); mel = mfe(torch.tensor(y)[None].to(dev))
    with torch.no_grad(): w = voc(mel, f0_track(y, mel.shape[2])[None].to(dev)) if a.f0 else voc(mel)
    w = fit(w, len(y))[0].cpu().numpy()
    for k, x in (("real", y), ("copy", w)):
        m = gates.measure(np.pad(x, (0, max(0, 2048 - len(x)))))
        if m["voiced_frac"] > 0.5 or k == "real": res[f"voiced_hnr_{k}"].append(np.clip(m["hnr"], -10, 40)); res[f"floor_{k}"].append(np.percentile(m["env"], 10) - m["env"].max())
for k, v in res.items(): print(k, round(float(np.nanmean(v)), 2), len(v))

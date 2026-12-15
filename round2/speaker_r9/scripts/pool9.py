"""pooled 5-voice table for several stages: python -I pool9.py tag1 tag2 ... (reads res/s6_<tag>[__voice].jsonl in speaker_r9/res; MACHINE scores, listener v6)"""
import json, os, sys, numpy as np
H = os.path.expanduser("~/kamal/phonics-model/round2/speaker_r9/res")
print("| stage | n | v6 top-1 | v6 ok | se(ok) | ok by voice (alice/bella/emma/george/heart) |\n|---|---|---|---|---|---|")
for t in sys.argv[1:]:
    R = []; by = []
    for v in ("", "__bella", "__emma", "__george", "__heart"):
        p = f"{H}/s6_{t}{v}.jsonl"
        if not os.path.exists(p): continue
        r = [json.loads(l) for l in open(p)]; R += r; by.append(np.mean([x["v6_ok"] for x in r]))
    n = len(R); o = np.mean([r["v6_ok"] for r in R]); tp = np.mean([r["v6_top1"] == r["sid"] for r in R])
    print(f"| {t} | {n} | {tp:.3f} | {o:.3f} | {np.sqrt(o*(1-o)/n):.3f} | " + " / ".join(f"{b:.2f}" for b in by) + " |")

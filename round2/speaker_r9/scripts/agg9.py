"""Aggregate listener-v6 scores: python agg9.py row1 row2 ...  (res/s6_<row>.jsonl) -> markdown rows: n, top-1, verifier-ok, mean p(intended). Standard error shown for ok."""
import json, os, sys, numpy as np
H = os.path.expanduser("~/kamal/phonics-model/round2/speaker_r9/res")
print("| row | n | v6 top-1 | v6 ok | se(ok) | p(intended) |\n|---|---|---|---|---|---|")
for k in sys.argv[1:]:
    p = f"{H}/s6_{k}.jsonl"
    if not os.path.exists(p): print(f"| {k} | missing |"); continue
    R = [json.loads(l) for l in open(p)]; n = len(R); t = np.mean([r["v6_top1"] == r["sid"] for r in R]); o = np.mean([r["v6_ok"] for r in R])
    print(f"| {k} | {n} | {t:.2f} | {o:.2f} | {np.sqrt(o*(1-o)/n):.02f} | {np.mean([r['v6_p'] for r in R]):.2f} |")

"""Aggregate score files. usage: agg.py scores.jsonl [more.jsonl ...]  -> per row: n, top-1, mean p(intended), accept@10% ; stops only and all."""
import sys, json, collections, numpy as np
STOPS = ["stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j"]
rs = [json.loads(l) for f in sys.argv[1:] for l in open(f)]
g = collections.defaultdict(list)
for r in rs: g[r["row"]].append(r)
def line(L):
    t1 = np.mean([r["v4_top3"][0][0] == r["sid"] for r in L]); p = np.mean([r["v4_p_intended"] for r in L]); a = np.mean([r["v4_p_intended"] > 0.222 for r in L])
    return f"n={len(L):3d} top1={t1:.2f} meanp={p:.2f} acc10={a:.2f}"
print("ROW | ALL | STOPS(p b t d ck g j) | CH+J")
for k, L in g.items():
    S = [r for r in L if r["sid"] in STOPS]; C = [r for r in L if r["sid"] in ("digraph-ch", "stop-j")]
    print(f"{k:22s} {line(L)} | {line(S) if S else '-'} | {line(C) if C else '-'}")
    if S and len({r['sid'] for r in S}) == 7 and len(S) <= 8*1 + 7:
        pass
PS = sorted({r["sid"] for r in rs if r["sid"] in STOPS + ["digraph-ch"]}, key=lambda s: (STOPS + ["digraph-ch"]).index(s))
print("\nper stop mean p(intended) by row")
print(f"{'row':22s}" + "".join(f"{s[-4:]:>7s}" for s in PS))
for k, L in g.items():
    print(f"{k:22s}" + "".join(f"{np.mean([r['v4_p_intended'] for r in L if r['sid']==s]) if any(r['sid']==s for r in L) else float('nan'):7.2f}" for s in PS))

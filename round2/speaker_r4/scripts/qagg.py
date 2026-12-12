"""usage: qagg.py quality.jsonl ...  -> per row: n, mean utmos, floor, edge, hiss, hnr, h4"""
import sys, json, collections, numpy as np
g = collections.defaultdict(list)
for f in sys.argv[1:]:
    for l in open(f): r = json.loads(l); g[r["row"]].append(r)
print(f"{'row':34s} {'n':>3s} {'utmos':>6s} {'floor':>7s} {'edge':>7s} {'hiss':>7s} {'hnr':>6s} {'h4':>6s}")
for k, L in g.items():
    m = lambda key: np.nanmean([r[key] for r in L])
    print(f"{k:34s} {len(L):3d} {m('utmos'):6.2f} {m('floor_db'):7.1f} {m('edge_db'):7.1f} {m('hiss_db'):7.1f} {m('hnr'):6.1f} {m('h4'):6.1f}")

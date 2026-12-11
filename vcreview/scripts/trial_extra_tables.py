"""Extra trial tables: fricatives per sound (both modes), and per voice drift. Writes results/trial_extra_tables.md"""
import json, numpy as np, os
from collections import defaultdict
V = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
out = []
W = out.append
FR = ["cons-s", "digraph-sh", "cons-f", "digraph-th-quiet", "cons-h", "cons-v", "cons-z", "digraph-th-voiced", "digraph-zh"]
W("### Trial: fricatives per sound, median over the clips and 6 voices (source -> converted): COG Hz / HF>3k share / voiced fraction\n")
W("| sound | clips per mode | source | Seed-VC f0 44k | Seed-VC 22k |\n|---|---|---|---|---|")
D = {m: [json.loads(l) for l in open(os.path.join(V, "work", f"trial_{m}_measure.jsonl"))] for m in ("f0", "plain")}
med = lambda X, k, f: float(np.median([x[f][k] for x in X]))
for sid in FR:
    X0 = [r for r in D["f0"] if r["sid"] == sid]
    if not X0: continue
    fmt = lambda X, f: f"{med(X, 'cog', f):.0f} / {med(X, 'hf3', f):.2f} / {med(X, 'voiced', f):.2f}"
    X1 = [r for r in D["plain"] if r["sid"] == sid]
    W(f"| {sid} | {len(X0)} | {fmt(X0, 'S')} | {fmt(X0, 'C')} | {fmt(X1, 'C')} |")
W("\n### Trial: per target voice (medians)\n")
W("| mode | voice | clips | loud-part duration ratio | clips longer by > 25 percent | DTW own / other | critic-free drift score (mean) |\n|---|---|---|---|---|---|---|")
from importlib import util
for m, R in D.items():
    g = defaultdict(list)
    for r in R: g[r["voice"]].append(r)
    for v, X in sorted(g.items()):
        W(f"| {m} | {v} | {len(X)} | {np.median([r['C']['dur20']/r['S']['dur20'] for r in X]):.2f} | {sum(r['C']['dur20']/r['S']['dur20']>1.25 for r in X)} | {np.median([r['dtw_self']/r['dtw_other_median'] for r in X]):.2f} | |")
open(os.path.join(V, "results", "trial_extra_tables.md"), "w").write("\n".join(out) + "\n")
print("\n".join(out))

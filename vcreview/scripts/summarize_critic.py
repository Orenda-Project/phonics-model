"""Summarise results/critic_trial_*.json: top-1 / top-3 / p(intended) on the REAL held-out speaker, mean and sd over seeds,
and a paired comparison against 'real_only' (same test clips): clips gained / lost and a bootstrap 95% interval for the top-1 difference."""
import sys, json, numpy as np
from collections import defaultdict
res = json.load(open(sys.argv[1]))
g = defaultdict(list)
for r in res: g[(r["fold"], r["cfg"], r["cond"])].append(r)
rng = np.random.default_rng(0)
out = ["| fold | config | training data | train clips | top-1 mean (sd over seeds) | top-3 | mean p(intended) | clips gained / lost vs real only | top-1 difference vs real only, 95% interval |", "|---|---|---|---|---|---|---|---|---|"]
for (fold, cfg, cond), rs in sorted(g.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2] != "real_only", kv[0][2])):
    t1 = [r["top1"] for r in rs]; t3 = [r["top3"] for r in rs]; p = [r["p_intended"] for r in rs]
    base = g[(fold, cfg, "real_only")]
    hb = np.mean([r["hit1"] for r in base], 0); hc = np.mean([r["hit1"] for r in rs], 0)
    d = hc - hb
    boots = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
    gl = f"{int((d > 0.5).sum())} / {int((d < -0.5).sum())}" if cond != "real_only" else "-"
    ci = f"{d.mean():+.3f} [{np.percentile(boots, 2.5):+.3f}, {np.percentile(boots, 97.5):+.3f}]" if cond != "real_only" else "-"
    out.append(f"| {fold[:1]} (test n={rs[0]['n_test']}) | {cfg} | {cond} | {rs[0]['n_train_clips']} | {np.mean(t1):.3f} ({np.std(t1):.3f}, {len(t1)} seeds) | {np.mean(t3):.3f} | {np.mean(p):.3f} | {gl} | {ci} |")
print("\n".join(out))

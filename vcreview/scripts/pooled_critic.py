"""Pool folds A and B (64 test clips from 2 real held-out speakers): top-1 difference vs real_only with a bootstrap over clips. Usage: pooled_critic.py results/critic_trial_X.json ..."""
import sys, json, numpy as np
rng = np.random.default_rng(1)
res = []
for f in sys.argv[1:]: res += json.load(open(f))
print("| config | training data | pooled top-1 (64 clips) | real only | difference [95% interval] | clips gained / lost | pooled top-3 diff | pooled p(intended) diff |\n|---|---|---|---|---|---|---|---|")
for cfg in ("wavlm10_gates_mlp", "wavlm8_gates_lr"):
    def get(cond, key):
        v = []
        for fold in ("A_train_course_test_teacher", "B_train_teacher_test_course"):
            rs = [r for r in res if r["cfg"] == cfg and r["fold"] == fold and r["cond"] == cond]
            if not rs: return None
            v.append(np.mean([r[key] for r in rs], 0) if key.startswith("hit") else None)
        return np.concatenate(v)
    base1, base3 = get("real_only", "hit1"), get("real_only", "hit3")
    conds = sorted({r["cond"] for r in res if r["cfg"] == cfg} - {"real_only"})
    for c in conds:
        h1, h3 = get(c, "hit1"), get(c, "hit3")
        if h1 is None: continue
        d = h1 - base1
        b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        # p(intended) pooled
        pi = lambda cond: np.mean([np.mean([r["p_intended"] for r in res if r["cfg"] == cfg and r["fold"] == fo and r["cond"] == cond]) for fo in ("A_train_course_test_teacher", "B_train_teacher_test_course")])
        print(f"| {cfg} | {c} | {h1.mean():.3f} | {base1.mean():.3f} | {d.mean():+.3f} [{np.percentile(b,2.5):+.3f}, {np.percentile(b,97.5):+.3f}] | {int((d>0.5).sum())} / {int((d<-0.5).sum())} | {(h3-base3).mean():+.3f} | {pi(c)-pi('real_only'):+.3f} |")

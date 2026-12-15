import json, numpy as np, os
rows = json.load(open(os.path.expanduser("~/kamal/phonics-model/exp_w2v_espeak/rows.json")))
def auc(s, y):
    s = np.array(s); y = np.array(y); p = s[y == 1]; n = s[y == 0]
    return float(((p[:, None] > n[None]).sum() + .5 * (p[:, None] == n[None]).sum()) / (len(p) * len(n)))
def best(s, y):
    s = np.array(s); y = np.array(y); out = None
    for t in sorted(set(s)):
        ac = int(((s >= t) & (y == 1)).sum()); aw = int(((s >= t) & (y == 0)).sum())
        if aw <= 3 and (out is None or ac > out[1]): out = (float(t), ac, aw)   # best threshold with at most 3 of 18 wrong accepted
    return out
for k in ("s1", "s2", "v6"):
    ab = [r for r in rows if r["cond"] in "AB"]
    a = [r for r in rows if r["cond"] == "A"]
    print(k, "AUC A+B %.3f" % auc([r[k] for r in ab], [r["ear"] for r in ab]), "A %.3f" % auc([r[k] for r in a], [r["ear"] for r in a]),
          "B %.3f" % auc([r[k] for r in rows if r["cond"] == "B"], [r["ear"] for r in rows if r["cond"] == "B"]))
    b = best([r[k] for r in a], [r["ear"] for r in a]); print("  A best thr (<=3/18 wrong): thr %.3f accepted-correct %d/29 wrong %d/18" % b if b else "  none")
    ref = [r for r in rows if r["cond"] == "ref"]
    if b: print("  ref accepted at that thr: %d/47" % sum(r[k] >= b[0] for r in ref))
    # per-sound unrestricted best (accuracy)
    ss = np.array([r[k] for r in a]); yy = np.array([r["ear"] for r in a])
    accs = [(((ss >= t) == (yy == 1)).mean(), t) for t in sorted(set(ss))]; print("  best accuracy %.2f at %.3f" % max(accs))
# v6 at its published thresholds
for t in (0.698, 0.793):
    a = [r for r in rows if r["cond"] == "A"]; print("v6 official thr", t, "accepted-correct", sum(r["v6"] >= t and r["ear"] for r in a), "/29 wrong", sum(r["v6"] >= t and not r["ear"] for r in a), "/18; ref accepted", sum(r["v6"] >= t for r in rows if r["cond"] == "ref"), "/47")

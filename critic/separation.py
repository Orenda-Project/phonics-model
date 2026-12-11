"""How well does the critic separate real clips from a generated / known-wrong set? Reads compare.py's scores_all.jsonl.
  python critic/separation.py report_dir/ [--exclude-sids aw-au]
Reports, restricted to sounds present in every set: AUC (real vs set) for p_intended and for -cos_dist, with a bootstrap 95% interval
(resampling SOUNDS, not clips, because clips of one sound are not independent), and a sign test over sounds (mean p_intended real > set)."""
import json, sys, os
import numpy as np
from collections import defaultdict
from math import comb


def auc(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return float(((a[:, None] > b[None]).sum() + 0.5 * (a[:, None] == b[None]).sum()) / (len(a) * len(b)))


def main(d):
    rows = [json.loads(l) for l in open(os.path.join(d, "scores_all.jsonl"))]
    cmp = json.load(open(os.path.join(d, "compare.json")))
    shared = set(cmp["shared_sounds"])
    by = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["sid"] in shared and r["p_intended"] is not None:
            by[r["set"]][r["sid"]].append(r)
    rng = np.random.default_rng(0)
    out = {}
    for n in by:
        if n == "REAL":
            continue
        res = {}
        for metric, f in (("p_intended", lambda r: r["p_intended"]), ("neg_cos_dist", lambda r: -r["cos_dist_nearest_real"] if r["cos_dist_nearest_real"] is not None else np.nan)):
            def clips(setn, sids):
                return [f(r) for s in sids for r in by[setn][s] if not np.isnan(f(r))]
            sids = sorted(shared)
            point = auc(clips("REAL", sids), clips(n, sids))
            boots = []
            for _ in range(1000):
                ss = list(rng.choice(sids, len(sids)))
                a, b = [f(r) for s in ss for r in by["REAL"][s]], [f(r) for s in ss for r in by[n][s]]
                a, b = [x for x in a if not np.isnan(x)], [x for x in b if not np.isnan(x)]
                if a and b:
                    boots.append(auc(a, b))
            res[metric] = {"auc_real_vs_set": round(point, 3), "ci95": [round(float(np.percentile(boots, 2.5)), 3), round(float(np.percentile(boots, 97.5)), 3)]}
        diffs = [np.mean([r["p_intended"] for r in by["REAL"][s]]) - np.mean([r["p_intended"] for r in by[n][s]]) for s in sorted(shared)]
        pos, neg = sum(x > 1e-6 for x in diffs), sum(x < -1e-6 for x in diffs)
        m = pos + neg
        p = sum(comb(m, k) for k in range(pos, m + 1)) / 2 ** m if m else 1.0
        res["sounds_real_better"], res["sounds_set_better"], res["sign_test_p_one_sided"] = int(pos), int(neg), round(p, 4)
        out[n] = res
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(d, "separation.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])

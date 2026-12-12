"""Crosstest step 3 (local, text only): scores.jsonl + thresholds.json -> tables (printed as markdown) + tables.json."""
import json, collections, sys, os, numpy as np
H = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
S = [json.loads(l) for l in open(f"{H}/scores.jsonl")]; TH = json.load(open(f"{H}/thresholds.json"))
inv = [l.split("\t") for l in open(f"{H}/../../inventory/en.tsv").read().splitlines()[1:]]; SIDS = json.load(open(f"{H}/../listener/sids.json")) if os.path.exists(f"{H}/../listener/sids.json") else [r[0] for r in inv]
rows = collections.OrderedDict()
for r in S: rows.setdefault(r["row"], []).append(r)
rows["real_T1_noSS"] = [r for r in rows["real_T1"] if r["voice"] != "wh_g002"]
ORDER = ["real_T1", "real_T1_noSS", "piper_r2b_int8", "piper_r1_calm", "tiny_alice", "tiny_v01", "tiny_v03", "tiny_v08", "tiny_alice_nat"]
def ci(k, n):  # Wilson 95%
    if n == 0: return (0, 0)
    p = k / n; z = 1.96; d = 1 + z * z / n; c = p + z * z / (2 * n); a = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)); return ((c - a) / d, (c + a) / d)
def stats(rs):
    n = len(rs); t1 = sum(r["v4_top3"][0][0] == r["sid"] for r in rs); t3 = sum(r["sid"] in [x[0] for x in r["v4_top3"]] for r in rs)
    return {"n": n, "top1": t1 / n, "top1_ci": ci(t1, n), "top3": t3 / n, "mean_p": float(np.mean([r["v4_p_intended"] for r in rs])),
            "acc10": float(np.mean([r["v4_p_intended"] > TH["v4_classifier"]["10"] for r in rs])), "acc5": float(np.mean([r["v4_p_intended"] > TH["v4_classifier"]["5"] for r in rs])),
            "p_not": float(np.mean([r["v4_p_not_clean"] for r in rs])),
            "D_top1": float(np.mean([r["D_top1"] == r["sid"] for r in rs])), "D_acc10": float(np.mean([r["D_p_intended"] > TH["armD_classifier"]["10"] for r in rs])),
            "ver_mean": float(np.mean([r["ver_p_correct"] for r in rs])), "ver_acc10": float(np.mean([r["ver_p_correct"] > TH["v5_verifier"]["10"] for r in rs])), "ver_acc5": float(np.mean([r["ver_p_correct"] > TH["v5_verifier"]["5"] for r in rs]))}
ST = {k: stats(rows[k]) for k in ORDER}
pc = lambda x: f"{round(100 * x)}%"
print("## main (v4 classifier)\n| row | clips | top-1 (95% int.) | top-3 | mean p(intended) | accept @10% | accept @5% | mean p(not clean) |\n|---|---|---|---|---|---|---|---|")
for k in ORDER:
    s = ST[k]; print(f"| {k} | {s['n']} | {pc(s['top1'])} ({round(100*s['top1_ci'][0])} to {round(100*s['top1_ci'][1])}) | {pc(s['top3'])} | {s['mean_p']:.2f} | {pc(s['acc10'])} | {pc(s['acc5'])} | {s['p_not']:.2f} |")
print("\n## second listener (v5 arm D classifier and v5 verifier)\n| row | D top-1 | D accept @10% | verifier mean p | verifier accept @10% | verifier accept @5% |\n|---|---|---|---|---|---|")
for k in ORDER:
    s = ST[k]; print(f"| {k} | {pc(s['D_top1'])} | {pc(s['D_acc10'])} | {s['ver_mean']:.2f} | {pc(s['ver_acc10'])} | {pc(s['ver_acc5'])} |")
# per sound
def per(rs):
    d = collections.defaultdict(list)
    for r in rs: d[r["sid"]].append(r)
    return d
P = {k: per(rows[k]) for k in ORDER}
print("\n## per sound: mean p(intended), v4\n| sound | real T1 (n) | real no SoundScript | Piper r2b | Piper r1 | tiny alice | tiny v01 | tiny v08 | tiny v03 |\n|---|---|---|---|---|---|---|---|---|")
mp = lambda k, s: np.mean([r["v4_p_intended"] for r in P[k][s]]) if s in P[k] else float("nan")
for s in SIDS:
    print(f"| {s} | {mp('real_T1', s):.2f} ({len(P['real_T1'].get(s, []))}) | {mp('real_T1_noSS', s):.2f} | " + " | ".join(f"{mp(k, s):.2f}" for k in ["piper_r2b_int8", "piper_r1_calm", "tiny_alice", "tiny_v01", "tiny_v08", "tiny_v03"]) + " |")
# 10 weakest
def weakest(k, n=10):
    L = sorted(SIDS, key=lambda s: mp(k, s))[:n]; out = []
    for s in L:
        r = P[k][s][0]; heard = r["v4_top3"][0]; out.append((s, mp(k, s), heard[0], heard[1], r["v4_p_not_clean"]))
    return out
for k in ["piper_r2b_int8", "tiny_alice", "piper_r1_calm"]:
    print(f"\n## 10 weakest sounds: {k}\n| sound | p(intended) | heard instead (top-1) | p(heard) | p(not clean) |\n|---|---|---|---|---|")
    for s, p, h, ph, pn in weakest(k): print(f"| {s} | {p:.2f} | {h} | {ph:.2f} | {pn:.2f} |")
both = sorted(set(s for s, *_ in weakest("piper_r2b_int8", 15)) & set(s for s, *_ in weakest("tiny_alice", 15)))
w10 = set(s for s, *_ in weakest("piper_r2b_int8")) & set(s for s, *_ in weakest("tiny_alice"))
wrong_both = [s for s in SIDS if P["piper_r2b_int8"][s][0]["v4_top3"][0][0] != s and P["tiny_alice"][s][0]["v4_top3"][0][0] != s]
print("\nboth-in-weakest-10:", sorted(w10)); print("both-in-weakest-15:", both); print("top-1 wrong for both (n=%d):" % len(wrong_both), wrong_both)
# paired comparison r2b vs tiny alice, per sound
a = np.array([P["piper_r2b_int8"][s][0]["v4_p_intended"] for s in SIDS]); b = np.array([P["tiny_alice"][s][0]["v4_p_intended"] for s in SIDS])
t1a = np.array([P["piper_r2b_int8"][s][0]["v4_top3"][0][0] == s for s in SIDS]); t1b = np.array([P["tiny_alice"][s][0]["v4_top3"][0][0] == s for s in SIDS])
rng = np.random.default_rng(0); d = [(t1a[i] .mean() - t1b[i].mean()) for i in (rng.integers(0, 47, 47) for _ in range(5000))]
print("paired top-1 diff r2b - tiny_alice: %.3f, bootstrap 95%% %.3f to %.3f; both right %d, only r2b %d, only tiny %d, neither %d" % (t1a.mean() - t1b.mean(), np.percentile(d, 2.5), np.percentile(d, 97.5), (t1a & t1b).sum(), (t1a & ~t1b).sum(), (~t1a & t1b).sum(), (~t1a & ~t1b).sum()))
dm = [(a[i].mean() - b[i].mean()) for i in (rng.integers(0, 47, 47) for _ in range(5000))]
print("mean p diff r2b - tiny_alice: %.3f, 95%% %.3f to %.3f" % (a.mean() - b.mean(), np.percentile(dm, 2.5), np.percentile(dm, 97.5)))
# real T1 by source
print("\nT1 by source:"); 
for v in sorted(set(r["voice"] for r in rows["real_T1"])): rs = [r for r in rows["real_T1"] if r["voice"] == v]; s = stats(rs); print(v, s["n"], pc(s["top1"]), pc(s["top3"]), f"{s['mean_p']:.2f}", pc(s["acc10"]))
# letter-name flag: clips where p(not clean) high
for k in ORDER[2:]: print(k, "clips with p(not clean) > 0.5:", sum(r["v4_p_not_clean"] > 0.5 for r in rows[k]))
json.dump({"stats": ST, "thresholds": TH}, open(f"{H}/tables.json", "w"), indent=1, default=float)

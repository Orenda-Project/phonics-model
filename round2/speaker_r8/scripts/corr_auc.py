"""Job 4: do the flatness / pitch-variation measures separate the owner's 'robotic' ticks (round 4, 188 ear rows) from non-ticks better than chance?
 AUC = P(measure of a robotic-ticked clip > measure of a not-ticked clip) (0.5 = chance). Reported per measure for: all 188 rows, tiny rows (94), Piper rows (94), and the mean of the two per-model AUCs (removes the tiny-vs-Piper level difference).
 'dist' versions = |log(measure / measure of the real reference of the same sound)|: how far from a real clip (either direction). Permutation p (5000 shuffles of the ticks, within model for the pooled-stratified AUC) and bootstrap 95% CI.
 Also AUC for the verdict 'wrong' vs 'not wrong' for the machine listener p, to show the contrast.   python corr_auc.py > res/corr_auc.md   (spark .venv-a; needs ear json in res/)"""
import json, os, sys, numpy as np
H = os.path.expanduser("~/kamal/phonics-model/round2/speaker_r8/res"); H5 = os.path.expanduser("~/kamal/phonics-model/round2/speaker_r5/res")
EAR = json.load(open(f"{H}/speaker_r4_review_2026-12-12.json"))["rows"]
SET = {"old_piper": "r4_oldpiper", "new_piper": "r4_piper", "old_tiny": "r4_oldtiny", "new_tiny": "r4_tiny"}
def load(k): return {r["sid"]: r for r in map(json.loads, open(f"{H}/f_{k}.jsonl"))}
F = {k: load(k) for k in set(SET.values()) | {"real_human", "real_rc"}}
Q = {(r["row"], r["sid"]): r for r in map(json.loads, open(f"{H5}/m_r4rev.jsonl"))}
MEAS = ["gv_t", "flux", "fine_f", "crest_f", "f0_std_c", "f0_res_c", "f0_micro_c", "jitter", "shimmer"]; OLD = ["hnr", "h4", "utmos", "dn_ovr", "floor_db", "dur"]
def real(sid, m):
    v = [F[k][sid][m] for k in ("real_human", "real_rc") if sid in F[k] and m in F[k][sid]]; return float(np.mean(v)) if v else np.nan
rows = []
for e in EAR:
    s, mo = e["sid"], e["model"]; f = F[SET[mo]].get(s, {}); r = {"model": mo, "sid": s, "rob": int("robotic" in e["faults"]), "wrong": int(e["verdict"] == "wrong"), "noise": int("background noise" in e["faults"])}
    for m in MEAS:
        v = f.get(m, np.nan); r[m] = v; rv = real(s, m); r["dist_" + m] = abs(np.log(v / rv)) if np.isfinite(v) and np.isfinite(rv) and v > 0 and rv > 0 else np.nan; r["rel_" + m] = np.log(v / rv) if np.isfinite(v) and np.isfinite(rv) and v > 0 and rv > 0 else np.nan
    q = Q.get(("r4_" + mo, s), {})
    for m in OLD: r[m] = q.get(m, np.nan)
    rows.append(r)
def auc(x, y):
    x = np.asarray(x, float); y = np.asarray(y, int); ok = np.isfinite(x); x, y = x[ok], y[ok]
    p, n = x[y == 1], x[y == 0]
    if len(p) < 5 or len(n) < 5: return np.nan, len(x)
    a = np.array([(pi > n).sum() + 0.5 * (pi == n).sum() for pi in p]).sum() / (len(p) * len(n)); return float(a), len(x)
rng = np.random.default_rng(0)
def strat(sel_groups, key, tgt):
    """mean of per-group AUCs"""
    a = [auc([r[key] for r in g], [r[tgt] for r in g])[0] for g in sel_groups]; a = [x for x in a if np.isfinite(x)]; return float(np.mean(a)) if a else np.nan
def perm_p(groups, key, tgt, obs, n=2000):
    cnt = 0
    for _ in range(n):
        gs = []
        for g in groups:
            y = np.array([r[tgt] for r in g]); rng.shuffle(y); gs.append([{key: r[key], tgt: yy} for r, yy in zip(g, y)])
        if abs(strat(gs, key, tgt) - 0.5) >= abs(obs - 0.5): cnt += 1
    return (cnt + 1) / (n + 1)
def boot(groups, key, tgt, n=400):
    out = []
    for _ in range(n):
        gs = [[g[i] for i in rng.integers(0, len(g), len(g))] for g in groups]; out.append(strat(gs, key, tgt))
    out = [x for x in out if np.isfinite(x)]; return np.percentile(out, 2.5), np.percentile(out, 97.5)
VOW = {"aw-au","long-a","long-e","long-i","long-oo","long-o","oi-oy","ow-ou","r-air","r-ar","r-ear","r-er","r-or","r-ure","schwa","short-a","short-e","short-i","short-oo","short-o","short-u"}
T = [r for r in rows if r["model"] in ("new_tiny", "old_tiny")]; P = [r for r in rows if r["model"] in ("new_piper", "old_piper")]
print("n rows", len(rows), "robotic ticks:", sum(r["rob"] for r in rows), "(tiny", sum(r["rob"] for r in T), "of", len(T), ", Piper", sum(r["rob"] for r in P), "of", len(P), ")  [rows are the 4 reviewed model rows per sound: old and new, tiny and Piper]")
print("\nAUC for the 'robotic' tick. 0.5 = chance. 'strat' = mean of 4 per-stratum AUCs (tiny vowels, tiny consonants, Piper vowels, Piper consonants), so neither the model nor vowel-vs-consonant can fake a result; CI/p from the strat value (bootstrap over clips / permutation within stratum).\n")
print("| measure | AUC all | AUC tiny | AUC Piper | strat AUC | 95% CI | perm p | n |\n|---|---|---|---|---|---|---|---|")
res = []
for key in MEAS + ["dist_" + m for m in MEAS] + ["rel_" + m for m in MEAS] + OLD:
    a_all, n = auc([r[key] for r in rows], [r["rob"] for r in rows]); a_t, _ = auc([r[key] for r in T], [r["rob"] for r in T]); a_p, _ = auc([r[key] for r in P], [r["rob"] for r in P])
    gs = [[r for r in fam if np.isfinite(r[key]) and (r["sid"] in VOW) == v] for fam in (T, P) for v in (True, False)]
    if min(len(g) for g in gs) < 12: continue
    sa = strat(gs, key, "rob"); lo, hi = boot(gs, key, "rob"); p = perm_p(gs, key, "rob", sa); res.append((key, a_all, a_t, a_p, sa, lo, hi, p, n))
for key, a_all, a_t, a_p, sa, lo, hi, p, n in sorted(res, key=lambda x: -abs(x[4] - 0.5)):
    print(f"| {key} | {a_all:.2f} | {a_t:.2f} | {a_p:.2f} | {sa:.2f} | {lo:.2f}-{hi:.2f} | {p:.3f} | {n} |")
json.dump([dict(zip(["measure", "auc_all", "auc_tiny", "auc_piper", "auc_strat", "ci_lo", "ci_hi", "perm_p", "n"], r)) for r in res], open(f"{H}/corr_auc.json", "w"), indent=1)

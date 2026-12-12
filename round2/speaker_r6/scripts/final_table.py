"""Master table for RESULTS.md (MACHINE numbers). Rows = clip sets. Columns: v6 top-1 / verifier-ok share / stops top-1 (frozen listener v6), v4 top-1 / mean p (listener used in round 5), paired ratios to real for crest_f, fine_f, f0_res_c (median over sounds, flatness / pitch micro-variation), meter P(robotic).
 python -I final_table.py set1 set2 ...   (spark .venv-a; needs res/s6_*, res/s4_* (optional), res/f_*)"""
import sys, json, os, numpy as np
H = os.path.expanduser("~/kamal/phonics-model/round2/speaker_r6/res"); ST = {"stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"}
sys.argv_ = sys.argv; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
def jl(p): return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
REF = {}
for m in ("crest_f", "fine_f", "f0_res_c", "gv_t", "flux"):
    d = {}
    for k in ("real_human", "real_rc"):
        for r in jl(f"{H}/f_{k}.jsonl"):
            if r.get(m) is not None and np.isfinite(r[m]): d.setdefault(r["sid"], []).append(r[m])
    REF[m] = {s: np.mean(v) for s, v in d.items()}
def ratio(k, m):
    d = {}
    for r in jl(f"{H}/f_{k}.jsonl"):
        v = r.get(m)
        if v is not None and np.isfinite(v) and r["sid"] in REF[m] and REF[m][r["sid"]] > 0 and v > 0: d[r["sid"]] = v / REF[m][r["sid"]]
    return np.median(list(d.values())) if len(d) >= 6 else float("nan")
print("| row | v6 top-1 | v6 verifier ok | v6 stops top-1 | v4 top-1 | v4 mean p | gv_t x real | flux x real | crest_f x real | fine_f x real | f0 residual x real |\n|---|---|---|---|---|---|---|---|---|---|---|")
for k in sys.argv[1:]:
    s6 = jl(f"{H}/s6_{k}.jsonl"); s4 = jl(f"{H}/s4_{k}.jsonl")
    c6 = (f"{np.mean([x['v6_top1']==x['sid'] for x in s6]):.2f} | {np.mean([x['v6_ok'] for x in s6]):.2f} | {sum(x['v6_top1']==x['sid'] for x in s6 if x['sid'] in ST)}/{sum(1 for x in s6 if x['sid'] in ST)}") if s6 else "- | - | -"
    c4 = (f"{np.mean([x['v4_top3'][0][0]==x['sid'] for x in s4]):.2f} | {np.mean([x['v4_p_intended'] for x in s4]):.2f}") if s4 else "- | -"
    print(f"| {k} (n={len(s6) or len(jl(f'{H}/f_{k}.jsonl'))}) | {c6} | {c4} | {ratio(k,'gv_t'):.2f} | {ratio(k,'flux'):.2f} | {ratio(k,'crest_f'):.2f} | {ratio(k,'fine_f'):.2f} | {ratio(k,'f0_res_c'):.2f} |")

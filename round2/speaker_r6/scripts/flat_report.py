"""Is the model mel flatter than real? Reads res/f_<set>.jsonl (measures6.py). Prints a markdown table: per set, median of each measure and the PAIRED ratio to the real reference clip of the same sound
(median over sounds of measure/real; below 1 = flatter / less varied than real), with a bootstrap 95% interval over sounds.  python flat_report.py set1 set2 ... [--ref real_both]"""
import sys, json, numpy as np, os
H = os.path.expanduser("~/kamal/phonics-model/round2/speaker_r6/res")
M = ["gv_t", "flux", "fine_f", "crest_f", "f0_std_c", "f0_res_c", "f0_micro_c", "jitter", "shimmer"]
def load(k):
    p = f"{H}/f_{k}.jsonl"; return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
def per_sid(rows, m):
    d = {}
    for r in rows:
        v = r.get(m)
        if v is not None and np.isfinite(v): d.setdefault(r["sid"], []).append(v)
    return {s: float(np.mean(v)) for s, v in d.items()}
def ref_table():
    out = {}
    for m in M:
        a = per_sid(load("real_human"), m); b = per_sid(load("real_rc"), m)
        out[m] = {s: np.mean([x[s] for x in (a, b) if s in x]) for s in set(a) | set(b)}
    return out
def main(sets):
    REF = ref_table(); rng = np.random.default_rng(0)
    print("| set | n | " + " | ".join(M) + " |\n|---|---|" + "---|" * len(M))
    for k in sets:
        rows = load(k); cells = []
        for m in M:
            d = per_sid(rows, m); common = [s for s in d if s in REF[m] and REF[m][s] > 0 and d[s] > 0]
            if len(common) < 6: cells.append("-"); continue
            rt = np.array([d[s] / REF[m][s] for s in common]); med = np.median(rt); bs = [np.median(rng.choice(rt, len(rt))) for _ in range(500)]
            cells.append(f"{np.median([d[s] for s in d]):.2f} ({med:.2f}x [{np.percentile(bs,2.5):.2f},{np.percentile(bs,97.5):.2f}], n={len(common)})")
        print(f"| {k} | {len(rows)} | " + " | ".join(cells) + " |")
    print("| REAL (human+RC mean per sound) | - | " + " | ".join(f"{np.median(list(REF[m].values())):.2f}" for m in M) + " |")
if __name__ == "__main__": main(sys.argv[1:])

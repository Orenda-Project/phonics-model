"""Per-sound table for the best run: venv-a on spark. usage: final_table.py SCORENAME BESTNAME [BASENAME]  -> prints markdown"""
import json, sys, os, csv, numpy as np, collections
SP = os.path.expanduser("~/kamal/phonics-model/round2/speaker_piper"); R = os.path.expanduser("~/kamal/phonics-model")
sc, best = sys.argv[1:3]; base = sys.argv[3] if len(sys.argv) > 3 else "r1base"
rows = [json.loads(l) for l in open(f"{SP}/scores/{sc}/scores_all.jsonl")]
inv = {r["sid"]: r for r in csv.DictReader(open(f"{R}/inventory/en.tsv"), delimiter="\t")}
def per(prefix):
    d = collections.defaultdict(list)
    for r in rows:
        if r["set"].startswith(prefix): d[r["sid"]].append(r)
    return d
B = per(best + "_s"); A = per(base + "_s"); D = per("r1def_s"); V = per("REAL")
T = json.load(open(f"{SP}/out/{best}/table.json")); ref = json.load(open(f"{SP}/scripts/ref_diag1.json"))["summ"]
print("| sound | target dur s | dur now s | real dur s | critic top-1 now (3 seeds) | heard as | real clip top-1 | round 1 as heard top-1 | voicing now / real | HNR now / real dB | seed spread |")
print("|---|---|---|---|---|---|---|---|---|---|---|")
for s in inv:
    if s not in T: continue
    t = T[s]; b = B[s]; v = V[s][0] if V[s] else None
    heard = collections.Counter(x["top1"] for x in b).most_common(1)[0][0]
    t1 = np.mean([x["rank_intended"] == 1 for x in b]); d1 = np.mean([x["rank_intended"] == 1 for x in D[s]]) if D[s] else float("nan")
    rv = ref["real_val"][s]
    print(f"| {s} | {t['target_dur']:.2f} | {t['m']['dur']:.2f} | {rv['dur']:.2f} | {t1:.2f} | {heard} | {int(v['rank_intended']==1) if v else '-'} | {d1:.2f} | {t['m']['voiced_frac']:.2f} / {rv['voiced_frac']:.2f} | {t['m']['hnr_db']:.1f} / {rv['hnr_db']:.1f} | {t['seedvar']:.0f} |")

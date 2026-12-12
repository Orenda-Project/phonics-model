"""Summary table of rows: frozen listener v6 numbers (MACHINE scores) over the sounds each row has. usage: table_sets.py set1 set2 ...  (spark .venv-a)
 columns: n clips; top-1 = share where v6 hears the intended sound; mean p(intended); verifier ok (p(correct) >= thr 10% wrong-passed, count and share); stops top-1 (8 stops/ch)."""
import sys, json, os, numpy as np
H = os.path.expanduser("~/kamal/phonics-model/round2/speaker_r6/res"); ST = {"stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"}
print("| row | n | top-1 | mean p | verifier ok | stops top-1 (of 8) | b p | g p |\n|---|---|---|---|---|---|---|---|")
for k in sys.argv[1:]:
    p = f"{H}/s6_{k}.jsonl"
    if not os.path.exists(p): print(f"| {k} | missing |"); continue
    r = [json.loads(l) for l in open(p)]; s = [x for x in r if x["sid"] in ST]; g = {x["sid"]: x for x in r}
    print(f"| {k} | {len(r)} | {np.mean([x['v6_top1']==x['sid'] for x in r]):.2f} | {np.mean([x['v6_p'] for x in r]):.2f} | {sum(x['v6_ok'] for x in r)} ({np.mean([x['v6_ok'] for x in r]):.2f}) | {sum(x['v6_top1']==x['sid'] for x in s)} of {len(s)} | {g['stop-b']['v6_p'] if 'stop-b' in g else float('nan'):.2f} | {g['stop-g']['v6_p'] if 'stop-g' in g else float('nan'):.2f} |")

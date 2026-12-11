"""print markdown tables from runs/*/eval_*.json (used to fill RESULTS.md).   python report.py runs/r1_hubert/eval_final.json ..."""
import sys, json
pc = lambda x: f"{x*100:.0f}%"
def ci(x): return f"{x[0]*100:.0f} to {x[1]*100:.0f}"
rows = []
for f in sys.argv[1:]:
    R = json.load(open(f)); v = R["verify_T1"]; h10, h5 = v["honest@10"], v["honest@5"]; ph = R["phones"]
    g = lambda k, m: (f"{pc(ph[k][m])}" if k in ph else "-")
    rows.append(f"| {R['tag']} | {pc(R['T1']['top1'])} ({ci(R['T1']['top1_ci'])}) | {pc(R['T1']['top3'])} | {pc(h10['accept_correct_T1'])} ({pc(h10['accept_wrong_T3'])}) | {pc(h5['accept_correct_T1'])} ({pc(h5['accept_wrong_T3'])}) | "
                f"{pc(R['T2']['top1'])} | {pc(R['VALreal']['top1'])} | {g('test_iso_all','top1')}/{g('test_iso_all','top3')} | {g('test_iso_child','top1')}/{g('test_iso_child','top3')} | {g('test_iso_child','accept_correct@10')} ({g('test_iso_child','accept_nearmiss@10')}) | {g('test_ctx_child','top1')} | {g('test_iso_cp','top1')} |")
print("| model | T1 top-1 (95% int.) | T1 top-3 | T1 accept-correct @10% (accept-wrong T3) | @5% | T2 top-1 (11) | VAL real top-1 | held-out phones iso top-1/top-3 | held-out CHILD phones iso top-1/top-3 | child accept-correct@10 (near-miss accepted) | child ctx top-1 | CP-speaker iso top-1 |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|")
print("\n".join(rows))

"""Per-gate value distributions on ACCEPTED takes, with suggested thresholds (PLAN 8.1 method).
Run for real in M1 after review R01. Manifest: a TSV with columns `path` and `sid` (accepted takes only).
  python eval/calibrate.py manifest.tsv
Suggestion = smallest/largest seen, widened by 10% (guess). Any gate that rejects an accepted take is wrong:
fix the gate, not the clip.
"""
import csv, os, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gates

rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8"), delimiter="\t"))
vals, fails = defaultdict(list), defaultdict(list)
for r in rows:
    for res in gates.run_gates(r["path"], r["sid"]):
        key = (r["sid"], res["gate"])
        if isinstance(res["value"], (int, float)):
            vals[key].append(res["value"])
        if res["passed"] is False:
            fails[res["gate"]].append(r["path"])
print(f"gates {gates.GATES_VERSION}, {len(rows)} accepted takes\n")
print(f"{'sound':<18}{'gate':<22}{'n':>3} {'min':>8} {'median':>8} {'max':>8}  suggested range (min-10%, max+10%)")
for (sid, gate), v in sorted(vals.items()):
    v = sorted(v)
    print(f"{sid:<18}{gate:<22}{len(v):>3} {v[0]:>8.3g} {v[len(v)//2]:>8.3g} {v[-1]:>8.3g}  {v[0] - abs(v[0]) * .1:.3g} .. {v[-1] + abs(v[-1]) * .1:.3g}")
print("\nAccepted takes rejected by v0 (each one means the gate is wrong):")
for gate, paths in sorted(fails.items()):
    print(f"  {gate}: {len(paths)}")

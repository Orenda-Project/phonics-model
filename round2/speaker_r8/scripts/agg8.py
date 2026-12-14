"""Pool the 5 voices of each row (TAG, TAG__bella, ...) and print v6 top-1, verifier-ok, stops top-1 with a binomial standard error, and the robotic meter mean. MACHINE numbers (listener v6 big, meter = round 6 relative meter).
 python -I agg8.py TAG1 TAG2 ...     (reads res/s6_*, res/f_*)"""
import json, os, sys, glob, subprocess, re, numpy as np
H = os.path.expanduser("~/kamal/phonics-model/round2/speaker_r8/res"); ST = {"stop-p", "stop-b", "stop-t", "stop-d", "stop-ck", "stop-g", "stop-j", "digraph-ch"}
def sets(t): return [os.path.basename(p)[3:-6] for p in sorted(glob.glob(f"{H}/s6_{t}.jsonl") + glob.glob(f"{H}/s6_{t}__*.jsonl"))]
print("| row | clips | v6 top-1 (SE) | v6 verifier ok (SE) | stops top-1 | meter P(robotic) |\n|---|---|---|---|---|---|")
for t in sys.argv[1:]:
    ss = sets(t); R = [r for s in ss for r in map(json.loads, open(f"{H}/s6_{s}.jsonl"))]; n = len(R)
    t1 = np.mean([r["v6_top1"] == r["sid"] for r in R]); ok = np.mean([r["v6_ok"] for r in R]); st = [r for r in R if r["sid"] in ST]; s1 = np.mean([r["v6_top1"] == r["sid"] for r in st])
    out = subprocess.run([sys.executable, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "meter.py")] + ss, capture_output=True, text=True).stdout
    mm = [float(m.group(1)) for m in re.finditer(r"^\| \S+ \| \d+ \| ([0-9.]+) \|", out.split("Meter =")[-1], re.M)]
    print(f"| {t} | {n} ({len(ss)} voices) | {t1:.2f} ({np.sqrt(t1*(1-t1)/n):.2f}) | {ok:.2f} ({np.sqrt(ok*(1-ok)/n):.2f}) | {s1:.2f} | {np.mean(mm):.2f} |")

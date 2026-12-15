"""preselect passing candidates before the (slow) v6 scoring: <=5 per speaker per sound, <=190 per sound. usage: preselect.py CUTDIR NPROC"""
import sys, json, glob, collections
D, N = sys.argv[1], int(sys.argv[2])
c = [json.loads(l) for f in sorted(glob.glob(D + "/cands_*.jsonl")) for l in open(f)]; c = [r for r in c if r["checks"]["pass"]]
sc = lambda r: 0.5 * r["conf"] + 0.15 * (r["stress"] > 0) + 0.15 * (r["position"] in ("pre_pause", "post_pause")) + 0.2 * min(r["dur"] / 0.25, 1)
by = collections.defaultdict(list)
for r in c: by[r["sound"]].append(r)
keep = []
for s, L in by.items():
    L.sort(key=sc, reverse=True); sp = collections.Counter(); k = []
    for r in L:
        if sp[r["speaker"]] >= 4 or len(k) >= 170: continue
        sp[r["speaker"]] += 1; k.append(r)
    keep += k
outs = [open(f"{D}/sel_{i}.jsonl", "w") for i in range(N)]
for i, r in enumerate(keep): outs[i % N].write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(c), "passing ->", len(keep), "to score")

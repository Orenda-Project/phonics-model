"""Per-sound listener-v6 table over 5 voices (alice + __bella/emma/george/heart): mean p(intended), verifier-ok count (of up to 5), most frequent top-1. MACHINE numbers.
 python -I persound9.py SOUNDS(comma|focus|all) tag1 tag2 ...   reads res/s6_<tag>[__voice].jsonl in speaker_r9/res, then speaker_r8/res"""
import json, os, sys, collections
R = os.path.expanduser("~/kamal/phonics-model/round2"); FOC = ["stop-g", "digraph-zh", "digraph-ng", "cons-v", "cons-l", "digraph-th-quiet"]
def rows(tag):
    out = []
    for v in ("", "__bella", "__emma", "__george", "__heart"):
        for d in ("speaker_r9", "speaker_r8"):
            p = f"{R}/{d}/res/s6_{tag}{v}.jsonl"
            if os.path.exists(p): out += [json.loads(l) for l in open(p)]; break
    return out
sel = sys.argv[1]; tags = sys.argv[2:]; D = {t: collections.defaultdict(list) for t in tags}
for t in tags:
    for r in rows(t): D[t][r["sid"]].append(r)
sids = FOC if sel == "focus" else (sorted({s for t in tags for s in D[t]}) if sel == "all" else sel.split(","))
print("| sound | " + " | ".join(f"{t} p / ok / top-1" for t in tags) + " |\n|---|" + "---|" * len(tags))
for s in sids:
    cells = []
    for t in tags:
        L = D[t].get(s, [])
        if not L: cells.append("-"); continue
        top = collections.Counter(r["v6_top1"] for r in L).most_common(1)[0][0]; cells.append(f"{sum(r['v6_p'] for r in L)/len(L):.2f} / {sum(bool(r['v6_ok']) for r in L)}/{len(L)} / {top}")
    print(f"| {s} | " + " | ".join(cells) + " |")

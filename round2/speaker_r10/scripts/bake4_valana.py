"""Analyse human_feats.jsonl: sound-ID accuracy of the held-out judge (argmax over the 25 consonants of peak posterior; models alone and summed)."""
import json, sys, collections
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from bake4_lib import CONS, WEAK
rows = [json.loads(l) for l in open(sys.argv[1])]
def scores(r, mode):
    sc = {}
    for s in CONS:
        v = []
        for n in (["xlsr", "timit"] if mode == "ens" else [mode]):
            x = r["f"][n]["peak"].get(s)
            if x is not None: v.append(x)
        sc[s] = sum(v) / len(v) if v else -1
    return sc
for mode in ("xlsr", "timit", "ens"):
    ok = collections.Counter(); n = collections.Counter(); conf = collections.defaultdict(collections.Counter)
    for r in rows:
        if r["src"] == "bar_harvest" and False: continue
        sc = scores(r, mode); top = max(sc, key=sc.get); n[r["sid"]] += 1; ok[r["sid"]] += top == r["sid"]; conf[r["sid"]][top] += 1
    tw = sum(n[s] for s in WEAK); ow = sum(ok[s] for s in WEAK)
    print(f"== {mode}: all {sum(ok.values())}/{sum(n.values())}  weak {ow}/{tw} = {ow/max(tw,1):.2f}")
    for s in CONS: print(f"  {s:18s} {ok[s]:3d}/{n[s]:3d}  {dict(conf[s].most_common(3))}")

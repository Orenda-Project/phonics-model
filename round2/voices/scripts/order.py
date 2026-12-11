"""work/prod_order.txt: source names in layers so a partial run still covers every sound with several speakers: layer k = k-th clip of each sound
(speakers rotated, training-split clips before test-split clips). Run in .venv-a."""
import json, os, collections
V = os.path.expanduser("~/kamal/phonics-model/round2/voices")
rows = [json.loads(l) for l in open(V + "/work/sources.jsonl")]
by = collections.defaultdict(list)
for r in rows: by[r["sid"]].append(r)
lay = []
for sid, L in by.items():
    L.sort(key=lambda r: (r["split"] == "test", r["speaker"], r["name"]))
    spk = collections.defaultdict(list)
    for r in L: spk[r["speaker"]].append(r)
    order = []; keys = sorted(spk, key=lambda s: (spk[s][0]["split"] == "test", s))
    i = 0
    while len(order) < len(L):
        for s in keys:
            if i < len(spk[s]): order.append(spk[s][i])
        i += 1
    lay.append(order)
out = []
for k in range(max(map(len, lay))):
    for order in sorted(lay, key=lambda o: o[0]["sid"]):
        if k < len(order): out.append(order[k]["name"])
open(V + "/work/prod_order.txt", "w").write("\n".join(out) + "\n"); print(len(out))

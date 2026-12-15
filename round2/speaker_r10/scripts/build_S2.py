"""Variant S2 = S + data fix for the voiced fricatives: the 4 sounds (v, z, th-voiced, zh) get their VCTK cuts (flag 249 in K, 407 rows) as dedicated-symbol isolated rows, and original isolated training clips with v6 < 0.2 for these sounds are dropped. usage: build_S2.py"""
import json, os, re
R = os.path.expanduser("~/kamal/phonics-model"); D = f"{R}/round2/speaker_r10/data/mix"
sym = json.load(open(f"{D}/S_symbols.json")); T = ("cons-v", "cons-z", "digraph-th-voiced", "digraph-zh")
bad = {json.loads(l)["row"].split("#")[0] and None for l in []}
bad = set(); cl = {}
for l in open(f"{R}/round2/speaker_r10/res/crit/trainchk/clips.jsonl"): x = json.loads(l); cl[x["row"]] = os.path.basename(x["path"])
for l in open(f"{R}/round2/speaker_r10/res/crit/trainchk/s6.jsonl"):
    x = json.loads(l)
    if x["v6_ver"] < 0.2: bad.add(os.path.basename(x["path"]) if "path" in x else cl.get(x.get("row")))
out = []; drop = conv = 0
for l in open(f"{D}/metadata_S.csv"):
    l = l.rstrip("\n")
    if not l: continue
    f, s, p = l.split("|")[:3]
    if f in bad: drop += 1; continue
    m = re.match(r"cut_vctka_(.+)_\d+\.wav$", f)
    if m and m.group(1) in T: p = f"1 0 {sym[m.group(1)]} 0 2"; conv += 1
    out.append(f"{f}|{s}|{p}")
open(f"{D}/metadata_S2.csv", "w").write("\n".join(out) + "\n"); print("dropped", drop, "converted cuts", conv, "rows", len(out), "bad set", len(bad))

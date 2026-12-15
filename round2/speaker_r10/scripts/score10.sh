#!/bin/bash
# usage: score10.sh OUTDIR  (clips.jsonl from eval10.py) -> OUTDIR/s6.jsonl (listener v6, MACHINE score) + summary line with old and recalibrated thresholds
H=~/kamal/phonics-model/round2/speaker_r9/scripts; O=$(realpath $1)
cd $H && HF_HUB_OFFLINE=1 ~/kamal/sound-garden-listen/venv/bin/python -I score6.py $O/clips.jsonl $O/s6.jsonl 2>&1 | tail -1
python3 - $O <<'P'
import json,sys
r=[json.loads(l) for l in open(sys.argv[1]+"/s6.jsonl")]; v=[x["v6_ver"] for x in r]; n=len(r)
W18={"stop-p","stop-ck","stop-g","cons-w","extra-qu","cons-f","cons-s","digraph-sh","digraph-th-quiet","cons-v","cons-z","digraph-th-voiced","digraph-zh","cons-h","digraph-ng","cons-l","cons-r","r-air"}
a=lambda t,s:sum(x["v6_ver"]>=t for x in r if s(x))
print(f"n={n} mean_ver={sum(v)/n:.3f} top1={sum(x['v6_top1']==x['sid'] for x in r)/n:.3f}")
for t,nm in ((0.698,"old 0.698"),(0.380,"recal 0.380 (provisional)")):
    print(f"{nm}: all {a(t,lambda x:1)}/47  of-ear-correct-29 {a(t,lambda x:x['sid'] not in W18)}/29  of-ear-wrong-18 {a(t,lambda x:x['sid'] in W18)}/18")
print("wrong18 passing recal:",sorted(x["sid"] for x in r if x["sid"] in W18 and x["v6_ver"]>=0.380))
P

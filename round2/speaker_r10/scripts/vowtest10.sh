#!/bin/bash
# Added-vowel gauntlet check for one export: plain takes (eval10 settings) for 3 voices, phone critic (phonrec10) on the 17 held/glide consonants.
# usage: vowtest10.sh EXPORT_TAG   (exports/<TAG>.onnx) -> res/vow/<TAG>_<voice>/phonrec.tsv + one summary line in logs/vowtest.txt
S=~/kamal/phonics-model/round2/speaker_r10; cd $S; T=$1; L=${LABEL:-$1}  # LABEL: result name (e.g. X2_8000F249 with FLAG=249)
PAT="cons-m cons-n digraph-ng cons-l cons-r cons-f cons-s digraph-sh digraph-th-quiet cons-v cons-z digraph-zh digraph-th-voiced cons-y cons-w cons-h extra-qu"
for v in vctk_p228 vctk_p236 vctk_p232; do
  D=res/vow/${L}_$v; [ -f $D/phonrec.tsv ] && continue
  nice -n 10 ~/kamal/phonics-model/.venv-piper/bin/python scripts/eval10.py exports/$T.onnx $D $v > /dev/null 2>&1
  PAT="$PAT" nice -n 10 ~/kamal/sound-garden-listen/venv/bin/python -I scripts/phonrec10.py $D > /dev/null 2>&1
done
python3 - $T <<'P' >> logs/vowtest.txt
import sys, glob, os
L = os.environ.get("LABEL") or sys.argv[1]
V = set("aeiouɑɐəɛɪʊʌɔæɒʉøɜɯɤœɨ"); T = sys.argv[1]; tot = bad = 0; per = {}
for f in glob.glob(f"res/vow/{L}_vctk_*/phonrec.tsv"):
    for l in open(f):
        sid, ph = (l.rstrip("\n").split("\t") + [""])[:2]; v = any(c in V for c in ph); tot += 1; bad += v; per.setdefault(sid, 0); per[sid] += v
k = ["cons-m", "cons-n", "digraph-sh", "cons-l", "cons-y"]
print(f"{L}: vowel heard {bad}/{tot} | m/n/sh/l/y {sum(per.get(s,0) for s in k)}/{3*len(k)} | " + " ".join(f"{s.split('-',1)[1]}:{per[s]}" for s in sorted(per)))
P
tail -1 logs/vowtest.txt

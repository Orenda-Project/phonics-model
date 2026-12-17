#!/bin/bash
# Added-vowel gauntlet check for one export: plain takes (eval10 settings) for 3 voices, phone critic (phonrec10) on the 17 held/glide consonants.
# usage: vowtest10.sh EXPORT_TAG   (exports/<TAG>.onnx) -> res/vow/<TAG>_<voice>/phonrec.tsv + one summary line in logs/vowtest.txt
# env: FLAG=249 / LABEL=name (result name, e.g. X2_8000F249); DRAWS=3 -> noise seeds 0,1,2 per voice (153 takes, less noisy), line labelled <TAG>x3 in logs/vowtest.txt
S=~/kamal/phonics-model/round2/speaker_r10; cd $S; T=$1; L=${LABEL:-$1}; N=${DRAWS:-1}
PAT="cons-m cons-n digraph-ng cons-l cons-r cons-f cons-s digraph-sh digraph-th-quiet cons-v cons-z digraph-zh digraph-th-voiced cons-y cons-w cons-h extra-qu"
for d in $(seq 0 $((N-1))); do
  SD=""; [ $d -gt 0 ] && SD="d${d}_"   # seed 0 keeps the plain directory name so earlier single-draw runs are reused
  for v in vctk_p228 vctk_p236 vctk_p232; do
    D=res/vow/${L}_${SD}$v; [ -f $D/phonrec.tsv ] && continue
    SEED=$d nice -n 10 ~/kamal/phonics-model/.venv-piper/bin/python scripts/eval10.py exports/$T.onnx $D $v > /dev/null 2>&1
    PAT="$PAT" nice -n 10 ~/kamal/sound-garden-listen/venv/bin/python -I scripts/phonrec10.py $D > /dev/null 2>&1
  done
done
OUTL=$L; [ $N -gt 1 ] && OUTL=${L}x$N
python3 - $OUTL $L <<'P' >> logs/vowtest.txt
import sys, glob
V = set("aeiouɑɐəɛɪʊʌɔæɒʉøɜɯɤœɨ"); OL, L = sys.argv[1:3]; tot = bad = 0; per = {}
fs = glob.glob(f"res/vow/{L}_vctk_*/phonrec.tsv") + (glob.glob(f"res/vow/{L}_d[0-9]_vctk_*/phonrec.tsv") if OL != L else [])
for f in fs:
    for l in open(f):
        sid, ph = (l.rstrip("\n").split("\t") + [""])[:2]; v = any(c in V for c in ph); tot += 1; bad += v; per.setdefault(sid, 0); per[sid] += v
k = ["cons-m", "cons-n", "digraph-sh", "cons-l", "cons-y"]; n = len(fs)
print(f"{OL}: vowel heard {bad}/{tot} | m/n/sh/l/y {sum(per.get(s,0) for s in k)}/{n*len(k)} | " + " ".join(f"{s.split('-',1)[1]}:{per[s]}" for s in sorted(per)))
P
tail -1 logs/vowtest.txt

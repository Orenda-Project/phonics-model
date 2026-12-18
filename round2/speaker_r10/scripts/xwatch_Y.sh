#!/bin/bash
# Gate watcher. 12-19: early steps first (sorted by step, then name); 3-draw vowtest only for Y* (single draw skipped: the gate reads x3 only);
# generated Yg* exports above step 1000 are skipped (logged in logs/xwatch_skipped.txt, export kept) because every best peaked at 250-500.
cd ~/kamal/phonics-model/round2/speaker_r10
while [ $(date +%s) -lt 1801375200 ]; do
  for o in $(ls exports/X_*.onnx exports/X2_*.onnx exports/Y*.onnx 2>/dev/null | grep -v fixnoise | awk -F_ "{s=\$NF; sub(/\\.onnx/,\"\",s); print s+0, \$0}" | sort -n -k1,1 -k2,2 | cut -d" " -f2); do
    b=$(basename $o .onnx); [ -f exports/$b.done ] || continue
    st=${b##*_}
    case $b in Yg*) if [ "$st" -gt 1000 ] 2>/dev/null; then grep -qx "$b" logs/xwatch_skipped.txt 2>/dev/null || echo "$b" >> logs/xwatch_skipped.txt; continue; fi;; esac
    did=0
    case $b in Y*) grep -q "^${b}x3:" logs/vowtest.txt || { DRAWS=3 bash scripts/vowtest10.sh $b >/dev/null 2>&1; did=1; };;
               *) grep -q "^$b:" logs/vowtest.txt || { bash scripts/vowtest10.sh $b >/dev/null 2>&1; did=1; };; esac
    tag=$(echo $b | tr -d _); [ -f res/ruler/$tag/agg.json ] || { bash scripts/ruler.sh $o $tag >> logs/ruler_dog.log 2>&1; did=1; }
    [ $did = 1 ] && continue 2   # re-sort after each scored export so the newest early steps go first
  done
  sleep 120
done

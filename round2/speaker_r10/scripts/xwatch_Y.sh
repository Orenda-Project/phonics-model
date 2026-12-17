#!/bin/bash
# vowtest (single draw) + ruler for every new X_/X2_/Y_ export, and for Y_ exports also vowtest with DRAWS=3 (153 takes, less noisy). One at a time, until deadline.
cd ~/kamal/phonics-model/round2/speaker_r10
while [ $(date +%s) -lt 1801375200 ]; do
  for o in $(ls exports/X_*.onnx exports/X2_*.onnx exports/Y_*.onnx 2>/dev/null | sort -V); do
    b=$(basename $o .onnx); [ -f exports/$b.done ] || continue
    grep -q "^$b:" logs/vowtest.txt || bash scripts/vowtest10.sh $b >/dev/null 2>&1
    case $b in Y_*) grep -q "^${b}x3:" logs/vowtest.txt || DRAWS=3 bash scripts/vowtest10.sh $b >/dev/null 2>&1;; esac
    tag=$(echo $b | tr -d _); [ -f res/ruler/$tag/agg.json ] || bash scripts/ruler.sh $o $tag >> logs/ruler_dog.log 2>&1
  done
  sleep 120
done

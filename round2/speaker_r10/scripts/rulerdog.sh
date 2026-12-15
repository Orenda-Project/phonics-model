#!/bin/bash
# runs the 564-clip ruler on every new R_/T_/K-latest export (one at a time, nice), appends to logs/ruler.txt
cd ~/kamal/phonics-model/round2/speaker_r10
while [ $(date +%s) -lt 1797400800 ]; do
  for o in $(ls exports/R_*.onnx exports/T_*.onnx exports/L_*.onnx exports/U_*.onnx exports/M_*.onnx 2>/dev/null | sort -V); do
    b=$(basename $o .onnx); tag=$(echo $b | tr -d _); [ -f exports/$b.done ] || continue
    [ -f res/ruler/$tag/agg.json ] && continue
    bash scripts/ruler.sh $o $tag >> logs/ruler_dog.log 2>&1
  done
  sleep 120
done

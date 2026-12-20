#!/bin/bash
# starts the remaining bake3 grids one at a time, only while MemAvailable >= 46 GB (40 GB floor + one job)
cd ~/kamal/phonics-model/round2/speaker_r10; P=~/kamal/sound-garden-listen/venv/bin/python
for T in "$@"; do
  while [ $(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo) -lt 46 ]; do sleep 30; done
  nohup nice -n 10 $P -I scripts/bake3_gen.py $T vctk_p228 grid ${RANGE:-0-2} > logs/bake3_${T}_grid_${RANGE:-0-2}.log 2>&1 &
  sleep 90
done

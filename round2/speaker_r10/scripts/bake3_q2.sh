#!/bin/bash
# runs bake3_gen jobs "MODEL RANGE" with at most 2 bake3_gen processes alive and MemAvailable >= 46 GB at each start
cd ~/kamal/phonics-model/round2/speaker_r10; P=~/kamal/sound-garden-listen/venv/bin/python
for J in "$@"; do set -- $J
  while [ $(pgrep -fc "bake3_gen.py") -ge 2 ] || [ $(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo) -lt 46 ]; do sleep 30; done
  nohup nice -n 10 $P -I scripts/bake3_gen.py $1 vctk_p228 grid $2 > logs/bake3_$1_grid_$2.log 2>&1 &
  sleep 60
done

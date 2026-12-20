#!/bin/bash
# dense extra draws for chosen sounds. usage: bake3_q3.py SIDS K0-K1 MODEL...   (max 2 bake3_gen alive, MemAvailable >= 46 GB at each start)
cd ~/kamal/phonics-model/round2/speaker_r10; P=~/kamal/sound-garden-listen/venv/bin/python; SIDS=$1; R=$2; shift 2
for M in "$@"; do
  while [ $(pgrep -fc "python -I scripts/bake3_gen.py") -ge 2 ] || [ $(awk "/MemAvailable/{print int(\$2/1048576)}" /proc/meminfo) -lt 46 ]; do sleep 30; done
  nohup nice -n 10 $P -I scripts/bake3_gen.py $M vctk_p228 sids $SIDS $R > logs/bake3_dense_${M}_$R.log 2>&1 &
  sleep 60
done

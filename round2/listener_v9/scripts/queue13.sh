#!/bin/bash
# usage: queue13.sh "NAME=m1:w1,m2:w2" ...  ONE own job at a time; each candidate waits until MemAvailable >= 46 GB (checked again right before launch).
V9=$HOME/kamal/phonics-model/round2/listener_v9; P=$HOME/kamal/sound-garden-listen/venv/bin/python; cd $V9
for spec in "$@"; do
  N=${spec%%=*}; M=${spec#*=}
  until [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -ge 46 ]; do sleep 60; done
  nice -n 10 $P -I scripts/soup13.py $N $M >> logs/soup13.log 2>&1 || { echo "soup failed $N" >> logs/cand13.log; continue; }
  ./scripts/cand13.sh $N >> logs/cand13_$N.out 2>&1
done
echo "QUEUE_END $*" >> logs/cand13.log

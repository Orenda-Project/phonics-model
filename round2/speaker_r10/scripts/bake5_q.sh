#!/bin/bash
# bake5 queue lane. usage: bake5_q.sh WAIT_PID LANE   (lane 1 or 2). nice 10, <=1 process per lane, needs >=46 GB available before every launch.
cd ~/kamal/phonics-model/round2/speaker_r10; P=~/kamal/sound-garden-listen/venv/bin/python; R=res/bake5
while kill -0 $1 2>/dev/null; do sleep 5; done
run() { while [ "$(free -g | awk '/Mem:/{print $7}')" -lt 46 ]; do sleep 20; done; echo "$(date +%T) start $*" >> $R/q$LANE.log; nice -n 10 $P -I -W ignore "$@" >> $R/q$LANE.log 2>&1; }
LANE=$2
WEAK=digraph-zh,digraph-ng,digraph-th-voiced,stop-p,cons-w
if [ "$LANE" = 1 ]; then
  run scripts/bake5_score.py ref
  run scripts/bake5_gen.py new E1_700 $WEAK 6
  run scripts/bake5_gen.py new E2_800 $WEAK 3
  run scripts/bake5_gen.py new E1_400 $WEAK 3
  run scripts/bake5_gen.py old Yg9_250 40
  run scripts/bake5_gen.py old Y11_500 25
  run scripts/bake5_gen.py old Yg28_500 25
else
  run scripts/bake5_gen.py new Yg9_250 $(cat $R/sidsA) 5
  run scripts/bake5_gen.py new Yg9_250 $(cat $R/sidsB) 5
fi
echo "$(date +%T) lane $LANE done" >> $R/q$LANE.log

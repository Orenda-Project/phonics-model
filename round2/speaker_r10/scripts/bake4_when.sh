#!/bin/bash
# usage: bake4_when.sh MAXMINE "cmd"  -> waits until MemAvailable >= 46 GB and fewer than MAXMINE of my bake4 processes run, then launches cmd (nice 10, detached)
cd ~/kamal/phonics-model/round2/speaker_r10
while true; do
  A=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); N=$(ps -eo pid,args | grep -E "bake4_feat.py|bake4_gen|train fit.*bk4|bake4_cut" | grep -v -E "grep|bake4_when|bash -c" | wc -l)
  [ "$A" -ge "${MINA:-46}" ] && [ "$N" -lt "$1" ] && break; sleep 30
done
echo "$(date +%H:%M) launching: $2 (avail $A GB, mine $N)" >> logs/bake4_when.log
setsid nohup nice -n 10 bash -c "$2" > /dev/null 2>&1 < /dev/null &

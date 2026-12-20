#!/bin/bash
# memory guard for my gauntlet-E jobs only: if MemAvailable < 40 GB, SIGTERM the newest of MY bake4 processes (by pid; never anyone else's). Runs until /tmp/bake4_guard.stop exists or 06:40.
cd ~/kamal/phonics-model/round2/speaker_r10
while [ ! -f /tmp/bake4_guard.stop ] && [ $(date +%H%M) -lt 0640 -o $(date +%H%M) -gt 1200 ]; do
  A=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
  if [ "$A" -lt 40 ]; then
    sleep 20; A2=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo); sleep 20; A3=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    [ "$A2" -lt 40 ] && [ "$A3" -lt 40 ] || continue   # a dip must last 40 s
    P=$(ps -eo pid,etimes,args | grep -E "scripts/bake4_feat.py|scripts/bake4_cut.py|scripts/bake4_gen|train fit .*bk4|scripts/bake4_judge.py" | grep -v -E "grep|bake4_guard|bake4_when" | grep -E "bk4|bake4_" | sort -k2 -n | head -1 | awk '{print $1}')
    [ -n "$P" ] && { echo "$(date +%H:%M:%S) avail ${A}GB < 40: SIGTERM my pid $P" >> logs/bake4_guard.log; kill $P; }
    sleep 60
  fi
  sleep 15
done

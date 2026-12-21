#!/bin/bash
# GAUNTLET L runner: gl_loop.sh LOGNAME DONE_PATTERN glv.py-args...   Runs ONE glv.py job at nice 10; starts only when MemAvailable >= 46 GB; if the job's own 40 GB guard stops it, waits and resumes (feats is resumable per chunk).
L=$1; PAT=$2; shift 2; V9=$HOME/kamal/phonics-model/round2/listener_v9; P=$HOME/kamal/sound-garden-listen/venv/bin/python; cd $V9; export HF_HUB_OFFLINE=1
for try in $(seq 1 40); do
  while [ "$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)" -lt 46 ]; do sleep 30; done
  echo "$(date +%T) launch try $try" >> logs/$L.log
  nice -n 10 $P -I scripts/glv.py "$@" >> logs/$L.log 2>&1
  grep -aq "$PAT" logs/$L.log && { echo "$(date +%T) DONE" >> logs/$L.log; exit 0; }
  grep -aq "Traceback" logs/$L.log && { echo "$(date +%T) ERROR" >> logs/$L.log; exit 1; }
  sleep 60
done

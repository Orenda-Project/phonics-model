#!/bin/bash
# Idle alarm (12-18, weekend). Called from both cron watchdogs every 10 min. Logs "IDLE ..." to round2/IDLE.log when NONE of our training processes
# (speaker piper train r10*, listener train_tiny9/10) has run for more than 20 min while MemAvailable is >= 54 GB (40 free + a 14 GB speaker start). Logging only.
# Status: round2/TRAIN_STATUS.txt always holds the latest check. Silent while ~/kamal/phonics-model/STOP_NEW exists (stopping on purpose).
D=${IDLE_DIR:-$HOME/kamal/phonics-model/round2}; NOW=$(date +%s)   # IDLE_DIR / IDLE_PAT only for testing
n=$(ps -eo cmd | grep -E "${IDLE_PAT:-[p]iper_tts.train fit .*voice_name en_GB-r10|[t]rain_tiny(9|10).py .*kamal/phonics-model|[t]rain_tiny(9|10).py .*listener_v6}" | wc -l)
mem=$(awk '/MemAvailable/{printf "%d", $2/1048576}' /proc/meminfo)
if [ "$n" -gt 0 ]; then echo $NOW > $D/idle_state; echo "$(date '+%m-%d %H:%M') RUNNING procs=$n mem_avail=${mem}GB" > $D/TRAIN_STATUS.txt; exit 0; fi
[ -f $D/idle_state ] || echo $NOW > $D/idle_state
gap=$(( (NOW - $(cat $D/idle_state)) / 60 ))
if [ -f $HOME/kamal/phonics-model/STOP_NEW ]; then echo "$(date '+%m-%d %H:%M') STOPPED (STOP_NEW) none running ${gap} min" > $D/TRAIN_STATUS.txt; exit 0; fi
if [ "$gap" -gt 20 ] && [ "$mem" -ge 54 ]; then
  l="$(date '+%m-%d %H:%M') IDLE no training process for ${gap} min, mem_avail=${mem}GB"; echo "$l" >> $D/IDLE.log; echo "$l" > $D/TRAIN_STATUS.txt
else echo "$(date '+%m-%d %H:%M') none running ${gap} min (mem_avail=${mem}GB, alarm after 20 min and >= 54 GB)" > $D/TRAIN_STATUS.txt; fi

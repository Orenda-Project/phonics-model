#!/bin/bash
# cron every 10 min: restart the overnight queue if it is not running (the pattern [q] keeps grep from matching itself).
bash ~/kamal/phonics-model/round2/idle_check.sh  # idle alarm (runs first: the exit below must not skip it)
cd ~/kamal/phonics-model/round2/speaker_r10
# 12-19: keep the gate watcher alive too (it had no restart; a reboot would have stopped all scoring)
ps -eo cmd | grep -q "[x]watch_Y.sh" || { echo "$(date +%m-%d\ %H:%M:%S) watchdog: xwatch not running, starting"; setsid nohup nice -n 10 bash scripts/xwatch_Y.sh >> logs/xwatch.log 2>&1 < /dev/null & }
ps -eo cmd | grep -q "[q]ueue_overnight.py$" && exit 0
echo "$(date '+%m-%d %H:%M:%S') watchdog: queue not running, restarting"
setsid nohup nice -n 10 python3 scripts/queue_overnight.py >> logs/queue_overnight.log 2>&1 < /dev/null &

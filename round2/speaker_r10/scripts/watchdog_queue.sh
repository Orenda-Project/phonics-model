#!/bin/bash
# cron every 10 min: restart the overnight queue if it is not running (the pattern [q] keeps grep from matching itself).
bash ~/kamal/phonics-model/round2/idle_check.sh  # idle alarm (runs first: the exit below must not skip it)
cd ~/kamal/phonics-model/round2/speaker_r10
ps -eo cmd | grep -q "[q]ueue_overnight.py$" && exit 0
echo "$(date '+%m-%d %H:%M:%S') watchdog: queue not running, restarting"
setsid nohup nice -n 10 python3 scripts/queue_overnight.py >> logs/queue_overnight.log 2>&1 < /dev/null &

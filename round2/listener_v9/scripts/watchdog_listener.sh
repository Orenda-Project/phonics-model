#!/bin/bash
# cron every 10 min: restart the listener v10 queue if it is not running
bash ~/kamal/phonics-model/round2/idle_check.sh  # idle alarm (runs first: the exit below must not skip it)
cd ~/kamal/phonics-model/round2/listener_v9
ps -eo cmd | grep -q "[q]ueue10.py$" && exit 0
echo "$(date "+%m-%d %H:%M:%S") watchdog: listener queue10 not running, restarting"
setsid nohup nice -n 10 python3 -I scripts/queue10.py >> logs/queue10.out 2>&1 < /dev/null &

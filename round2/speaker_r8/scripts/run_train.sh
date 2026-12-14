#!/bin/bash
# usage: run_train.sh NAME [train_ac8.py flags]   (spark). Checks load, starts ONE training with nice, logs to logs/NAME.log. Re-run the same line to resume from ck/NAME.pt.
N=$1; shift; R=~/kamal/phonics-model; H=$R/round2/speaker_r8
if [ "$(pgrep -fc "speaker_r8/scripts/train_ac8.py --name")" -ge 2 ]; then echo "two of our trainings already run; not starting"; exit 1; fi
FREE=$(free -g | awk '/Mem:/{print $7}'); [ "$FREE" -lt 50 ] && { echo "memory free $FREE GB < 40"; exit 1; }
uptime; nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader
cd $R/round2/speaker_tiny && setsid nohup nice -n 10 $R/.venv-a/bin/python -I $H/scripts/train_ac8.py --name $N "$@" >> $H/logs/$N.log 2>&1 < /dev/null &
echo started $N

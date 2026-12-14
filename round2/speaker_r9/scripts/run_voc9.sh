#!/bin/bash
# usage: run_voc9.sh NAME [train_vocbb9.py flags]  (spark). Load checks, then ONE nohup nice training; re-run the same line to resume from ck/NAME.pt.
N=$1; shift; R=~/kamal/phonics-model; H=$R/round2/speaker_r9
FREE=$(free -g | awk '/Mem:/{print $7}'); [ "$FREE" -lt 50 ] && { echo "available memory $FREE GB < 50: not starting"; exit 1; }
if pgrep -f "speaker_r9/scripts/train_" >/dev/null; then echo "one of our r9 trainings already runs"; exit 1; fi
uptime; nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader
cd $R/round2/speaker_tiny && setsid nohup nice -n 10 $R/.venv-a/bin/python -I $H/scripts/train_vocbb9.py --name $N "$@" >> $H/logs/$N.log 2>&1 < /dev/null &
echo started $N

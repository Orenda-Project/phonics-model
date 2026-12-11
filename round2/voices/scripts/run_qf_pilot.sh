#!/bin/sh
cd ~/kamal/phonics-model/round2/voices
Y=~/kamal/phonics-model/.venv-a/bin/python; P=$PWD/work/pilot_src.txt
$Y scripts/qf.py knnvc v08,v14 $P
while pgrep -f "vc_other.py openvoice" > /dev/null; do sleep 10; done
$Y scripts/qf.py openvoice v01,v08,v14 $P

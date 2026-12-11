#!/bin/sh
cd ~/kamal/phonics-model/round2/voices
Y=~/kamal/phonics-model/.venv-a/bin/python; P=$PWD/work/pilot_src.txt
while [ $(ls raw/seedvc_f0/v14 | wc -l) -lt 88 ]; do sleep 15; done
$Y scripts/qf.py seedvc_f0 v01,v14 $P
while [ $(ls raw/seedvc/v14 | wc -l) -lt 88 ]; do sleep 15; done
$Y scripts/qf.py seedvc v14 $P
$Y scripts/qf.py knnvc v14 $P

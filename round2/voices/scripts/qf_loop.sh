#!/bin/sh
cd ~/kamal/phonics-model/round2/voices
Y=~/kamal/phonics-model/.venv-a/bin/python; W=$PWD/work
ALL=v01,v02,v03,v04,v05,v06,v07,v08,v09,v10,v11,v12,v13,v14,v15
while [ ! -f work/STOP_QF ]; do
 $Y scripts/qf.py seedvc $ALL $W/prod_plain.txt
 $Y scripts/qf.py seedvc_f0 $ALL $W/prod_f0.txt
 $Y scripts/qf.py openvoice $ALL $W/prod_ov.txt
 sleep 60
done

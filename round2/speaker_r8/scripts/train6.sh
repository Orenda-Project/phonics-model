#!/bin/bash
# usage: train6.sh NAME STEPS LR [extra flags]   (spark; run from anywhere). Common settings = round 5 acoustic model (v5c recipe: items8, f0, glide, delta_w 1, f0smooth 15, stop weights) fine-tuned from ck/ac_v5c.pt.
N=$1; S=$2; LR=$3; shift 3
cd ~/kamal/phonics-model/round2/speaker_tiny
../../.venv-a/bin/python -I ../speaker_r8/scripts/train_ac6.py --name $N --steps $S --lr $LR --stop_w 4.0 --stop_boost 2.0 --stop_hold 8 --f0 --glide --delta_w 1.0 --data data/items8.pkl --f0smooth 15 --init ck/ac_v5c.pt "$@" > ../speaker_r8/res/train_$N.log 2>&1

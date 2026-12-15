#!/bin/bash
# score every overnight speaker stage like j9pub: 5 voices, listener v6 (machine score). one stage at a time, nice 10
cd ~/kamal/phonics-model/round2/speaker_r9/scripts
H=~/kamal/phonics-model/round2/speaker_r9
for T in j9pub_x1 j9pub_x2 j9pub_x3 j9pub_x4 j9pub_x5 j9int; do
  ./evalv9.sh $T $H/ck/$T.pt $H/ck/$T.pt > $H/logs/ev_$T.log 2>&1
  ./../../../.venv-a/bin/python -I agg9.py $T ${T}__bella ${T}__emma ${T}__george ${T}__heart > $H/res/agg_$T.md 2>&1
done
echo ALLDONE > $H/logs/score_overnight.done

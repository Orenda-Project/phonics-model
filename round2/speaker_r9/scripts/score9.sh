#!/bin/bash
# usage: score9.sh set1 set2 ...   (spark) -> res/s6_<set>.jsonl (listener v6, a MACHINE score) ; add MEAS=1 for res/f_<set>.jsonl (robotic-meter inputs)
H=~/kamal/phonics-model/round2/speaker_r9; S6=$H/scripts
for k in "$@"; do
  [ -s $H/res/s6_$k.jsonl ] || (cd $S6 && HF_HUB_OFFLINE=1 ~/kamal/sound-garden-listen/venv/bin/python -I score6.py $H/res/clips_$k.jsonl $H/res/s6_$k.jsonl 2>&1 | tail -1)
  if [ -n "$MEAS" ]; then [ -s $H/res/f_$k.jsonl ] || (cd $S6 && ~/kamal/phonics-model/.venv-a/bin/python -I measures6.py $H/res/clips_$k.jsonl $H/res/f_$k.jsonl 2>&1 | tail -1); fi
done

#!/bin/bash
# usage: score7.sh set1 set2 ...   (spark) -> res/s6_<set>.jsonl (listener v6) + res/f_<set>.jsonl (measures6: robotic-meter inputs)
H=~/kamal/phonics-model/round2/speaker_r7; S6=~/kamal/phonics-model/round2/speaker_r6/scripts
for k in "$@"; do
  [ -s $H/res/s6_$k.jsonl ] || (cd $S6 && HF_HUB_OFFLINE=1 ~/kamal/sound-garden-listen/venv/bin/python -I score6.py $H/res/clips_$k.jsonl $H/res/s6_$k.jsonl 2>&1 | tail -1)
  [ -s $H/res/f_$k.jsonl ] || (cd $S6 && ~/kamal/phonics-model/.venv-a/bin/python -I measures6.py $H/res/clips_$k.jsonl $H/res/f_$k.jsonl 2>&1 | tail -1)
done

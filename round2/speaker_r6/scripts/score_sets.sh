#!/bin/bash
# usage: score_sets.sh set1 set2 ...  -> res/s6_<set>.jsonl for each (listener v6)
B=~/kamal/phonics-model/round2/speaker_r6
for k in "$@"; do $B/scripts/score6.sh $B/res/clips_$k.jsonl $B/res/s6_$k.jsonl 2>&1 | tail -1; done

#!/bin/bash
# re-measure and re-score the tiny candidate sets (spark). usage: rerun_cands.sh set1 set2 ...
cd ~/kamal/phonics-model/round2/speaker_r8; P=../../.venv-a/bin/python; B=$PWD
for k in "$@"; do TORCH_HOME=$B/../speaker_r4/torchhub $P -I scripts/measures6.py res/clips_$k.jsonl res/f_$k.jsonl > res/f_$k.log 2>&1 & done
./scripts/score_sets.sh "$@" > /dev/null 2>&1
for k in "$@"; do bash ../speaker_r4/scripts/score.sh $B/res/clips_$k.jsonl $B/res/s4_$k.jsonl --noreal > /dev/null 2>&1; done
wait; echo done > res/rerun_cands.done

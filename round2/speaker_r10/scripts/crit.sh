#!/bin/bash
# usage: runcrit.sh DIR TAG   (DIR has the 47 wavs; scores v6 if no s6.jsonl, then critic vs human refs)
cd ~/kamal/phonics-model/round2/speaker_r10; D=$(realpath $1)
[ -f $D/clips.jsonl ] || python3 /tmp/mkclips.py $D
[ -f $D/s6.jsonl ] || bash scripts/score10.sh $D | tail -4
nice -n 15 ~/kamal/phonics-model/.venv-a/bin/python scripts/critic10.py $D res/crit/r9_ref $2 2>/dev/null

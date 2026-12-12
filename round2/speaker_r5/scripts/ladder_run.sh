#!/bin/bash
# usage: ladder_run.sh NAME [extra copy_synth args]   (spark). copy-synthesis of the 315 real clips through ck/NAME.pt + all measures + frozen listener
cd ~/kamal/phonics-model/round2/speaker_r5; source ../../.venv-a/bin/activate; N=$1; shift
python -I scripts/copy_synth.py $N --ck ck/$N.pt "$@" 2>&1 | grep -v -i warn | tail -n 2
scripts/run_eval.sh cp_$N
../speaker_r4/scripts/score.sh $PWD/res/clips_cp_$N.jsonl $PWD/res/s_cp_$N.jsonl --noreal 2>&1 | tail -n 1

#!/bin/bash
# usage: run_train.sh NAME C STEPS [extra args]   restartable: rerun the same line after a reboot, it resumes ck/NAME.pt
cd ~/kamal/phonics-model/round2/speaker_r7/scripts
N=$1; C=$2; S=$3; shift 3
exec ~/kamal/phonics-model/.venv-a/bin/python -I train_voc7.py --name $N --c $C --steps $S "$@" >> ../logs/$N.log 2>&1

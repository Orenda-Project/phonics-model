#!/bin/bash
# (spark) relaunch the round 7 vocoder trainings that are not running (all resume from their ck/NAME.pt); safe to run any number of times
cd ~/kamal/phonics-model/round2/speaker_r7/scripts
launch() { n=$1; shift; if ! pgrep -u $USER -f "train_voc7.py --name $n " > /dev/null; then nohup ./run_train.sh $n "$@" > /dev/null 2>&1 & echo "launched $n"; fi; }
launch p176 176 8000 --seg 4096 --blur_p 0.5 --prune_init --lr 1e-4 --save_every 500
launch p248 248 8000 --seg 4096 --blur_p 0.5 --prune_init --lr 1e-4 --save_every 500
launch p352 352 8000 --seg 4096 --blur_p 0.5 --prune_init --lr 1e-4 --save_every 500
launch h512 512 8000 --seg 4096 --blur_p 0.5 --init_hifigan --lr 1e-4 --save_every 500

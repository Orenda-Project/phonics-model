#!/bin/bash
cd ~/kamal/phonics-model/round2/speaker_r7/scripts
P=~/kamal/phonics-model/.venv-a/bin/python
$P -I train_voc7.py --name bench --c 248 --bench 40 --steps 100 > ../logs/bench_d.log 2>&1
$P -I train_voc7.py --name bench --c 248 --bench 40 --steps 100 --no_d > ../logs/bench_nod.log 2>&1

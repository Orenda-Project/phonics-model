#!/bin/sh
cd ~/kamal/phonics-model/round2/voices
export PATH=$HOME/kamal/bin:$PATH PYTHONPATH=$HOME/kamal/seedvc-extra
P=$PWD/work/pilot_src.txt
K=~/kamal/sound-garden-voice/venv/bin/python
( $K scripts/vc_other.py knnvc v01,v08,v14 $P > logs/pilot_knn.log 2>&1; $K scripts/vc_other.py openvoice v01,v08,v14 $P > logs/pilot_ov.log 2>&1 ) &
( PYTHONPATH= ~/kamal/tts-zoo/envs/cosy/bin/python scripts/vc_other.py cosyvoice_vc v01,v08,v14 $P > logs/pilot_cosy.log 2>&1 ) &
wait

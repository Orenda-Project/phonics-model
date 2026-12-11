#!/bin/sh
cd ~/kamal/phonics-model/round2/voices
export PATH=$HOME/kamal/bin:$PATH PYTHONPATH=$HOME/kamal/seedvc-extra
K=~/kamal/sound-garden-voice/venv/bin/python
P=$PWD/work/pilot_src.txt
$K scripts/vc_seed.py seedvc v01,v08,v14 $P && $K scripts/vc_seed.py seedvc_f0 v01,v08,v14 $P

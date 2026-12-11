#!/bin/sh
# usage: run_prod2.sh METHOD VOICES SRCFILE  (abs)
cd ~/kamal/phonics-model/round2/voices
export PATH=$HOME/kamal/bin:$PATH PYTHONPATH=$HOME/kamal/seedvc-extra
K=~/kamal/sound-garden-voice/venv/bin/python
$K scripts/vc_seed.py $1 $2 $3

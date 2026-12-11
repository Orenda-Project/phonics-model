#!/bin/sh
cd ~/kamal/phonics-model/round2/voices
export PATH=$HOME/kamal/bin:$PATH PYTHONPATH=
PYTHONPATH= ~/kamal/tts-zoo/envs/cosy/bin/python scripts/vc_other.py cosyvoice_vc $1 $PWD/work/pilot_src.txt

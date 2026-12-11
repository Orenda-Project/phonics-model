#!/bin/sh
# production plain Seed-VC for one voice group: run_prod_plain.sh v02,v03 [seedvc|seedvc_f0] [srclist|all]
cd ~/kamal/phonics-model/round2/voices
export PATH=$HOME/kamal/bin:$PATH PYTHONPATH=$HOME/kamal/seedvc-extra
K=~/kamal/sound-garden-voice/venv/bin/python
$K scripts/vc_seed.py ${2:-seedvc} $1 ${3:-all}

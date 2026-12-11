#!/bin/sh
cd ~/kamal/phonics-model/round2/voices
export PATH=$HOME/kamal/bin:$PATH PYTHONPATH=$HOME/kamal/seedvc-extra
K=~/kamal/sound-garden-voice/venv/bin/python; W=$PWD/work
case $1 in
 A) $K scripts/vc_seed.py seedvc v02,v03,v04,v05 $W/prod_plain.txt;;
 B) $K scripts/vc_seed.py seedvc v06,v07,v09,v10 $W/prod_plain.txt;;
 C) $K scripts/vc_seed.py seedvc v11,v12,v13,v15 $W/prod_plain.txt;;
 F) $K scripts/vc_seed.py seedvc_f0 v02,v03,v04,v05,v06,v07,v09,v10,v11,v12,v13,v15 $W/prod_f0.txt;;
 O) $K scripts/vc_other.py openvoice all $W/prod_ov.txt;;
esac
case $1 in
 P) $K scripts/vc_seed.py seedvc v01,v14 $W/prod_plain.txt; $K scripts/vc_seed.py seedvc_f0 v01,v14 $W/prod_f0.txt;;
esac
case $1 in
 Q) $K scripts/vc_seed.py seedvc v08 $W/prod_plain.txt; $K scripts/vc_seed.py seedvc_f0 v08 $W/prod_f0.txt;;
esac

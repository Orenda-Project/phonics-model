#!/bin/bash
# one job at a time, nice 10. Resume: run again (existing outputs are skipped).
cd ~/kamal/phonics-model/round2/vc_aug
export PATH=$HOME/kamal/bin:$PATH PYTHONPATH=$HOME/kamal/seedvc-extra
SV=$HOME/kamal/sound-garden-voice/venv/bin/python; ZP=$HOME/kamal/vc-zoo/zenv/bin/python
nice -n 10 $SV run_convert.py seed > logs_seed.log 2>&1
nice -n 10 $SV run_convert.py openvoice > logs_openvoice.log 2>&1
nice -n 10 $SV run_convert.py knnvc > logs_knnvc.log 2>&1
nice -n 10 $ZP run_convert.py praat > logs_praat.log 2>&1
nice -n 10 $ZP run_convert.py eqmatch > logs_eqmatch.log 2>&1
echo ALLDONE > logs_done.txt

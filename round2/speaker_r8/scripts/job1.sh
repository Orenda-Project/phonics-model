#!/bin/bash
# Job 1 (inference only): synth r5 (old vocoder) and r7 (p352) from the r5 acoustic model; copy-synthesis rows for p352; score all with listener v6 + measures.
R=~/kamal/phonics-model; H=$R/round2/speaker_r8; PY=$R/.venv-a/bin/python; ST=$R/round2/speaker_tiny
cd $H/scripts
while [ "$(stat -c %s $H/ck/p352.pt 2>/dev/null)" != "627351167" ]; do sleep 10; done
nice -n 10 $PY -I synth8.py a5_tiny --ac $ST/ck/ac_v5a.pt --voc tiny
nice -n 10 $PY -I synth8.py a5_p352 --ac $ST/ck/ac_v5a.pt --voc p352
nice -n 10 $PY -I cs_student8.py p352 $H/ck/p352.pt
nice -n 10 ./score8.sh real_human real_rc cp_real_human cp_real_rc cs_p352_real_human cs_p352_real_rc t5 a5_tiny a5_p352
echo JOB1 DONE

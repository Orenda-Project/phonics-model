#!/bin/bash
# one checkpoint end to end: export ONNX, sweep synthesis settings, final synth with the chosen settings, critic, words.
# usage: evaluate.sh RUN STEP [ids.json]   (venv-a for the python parts; run from anywhere)
R=$HOME/kamal/phonics-model; SP=$R/round2/speaker_piper; RUN=$1; STEP=$2; IDS=${3:-ids2.json}; N=${RUN}_$STEP
P=$R/.venv-a/bin/python; cd $SP/scripts
bash export2.sh $RUN $STEP
O=$SP/exports/$RUN/step$STEP.onnx
nice $P synth_score.py sweep $O $N --ids $IDS > $SP/logs/sweep_$N.log 2>&1
nice $P resettle.py $N $IDS >> $SP/logs/sweep_$N.log 2>&1
nice $P synth_score.py final $O $N --ids $IDS > $SP/logs/final_$N.log 2>&1; tail -1 $SP/logs/final_$N.log
nice bash critic_run.sh $N $N | grep -E "REAL|_s[0-9]"
nice $P words2.py $O $N 2>&1 | grep -E "^$N "
ls -la $O | awk '{print $5}'

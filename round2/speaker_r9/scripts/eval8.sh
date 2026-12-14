#!/bin/bash
# usage: eval8.sh TAG AC_CKPT VOC [extra synth8 flags]   (spark; inference only). VOC = tiny | p352 | /abs/path/joint.pt . Synthesises 47 sounds (voice alice, seedvc, r5 lengths, gate -8.5, jitter 20 cents unless --f0res given), scores them with listener v6 + measures.
R=~/kamal/phonics-model; H=$R/round2/speaker_r8; PY=$R/.venv-a/bin/python; T=$1; AC=$2; V=$3; shift 3
cd $H/scripts
case "$*" in *--f0res*) ;; *) set -- "$@" --f0res 20;; esac
nice -n 10 $PY -I synth8.py $T --ac $AC --voc $V "$@" 2>&1 | tail -1
nice -n 10 ./score8.sh $T

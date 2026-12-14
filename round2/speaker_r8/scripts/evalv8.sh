#!/bin/bash
# usage: evalv8.sh TAG AC_CKPT VOC [flags]  -> eval8.sh for the voices alice (TAG) and bella emma george heart (TAG__voice): 5 x 47 clips so one-clip noise averages out. Inference only.
T=$1; shift; cd ~/kamal/phonics-model/round2/speaker_r8/scripts
[ -s ../res/s6_$T.jsonl ] || ./eval8.sh $T "$@"
for v in bella emma george heart; do [ -s ../res/s6_${T}__$v.jsonl ] || ./eval8.sh ${T}__$v "$@" --voice $v; done
